"""Tensor preparation, model scoring, and rewards for GRPO."""

from collections.abc import Callable
from typing import Literal, cast

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedTokenizerBase

#分块计算分数，先展平前两维，为了降低峰值显存
_SCORING_CHUNK_SIZE = 256

#数据预处理
def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """把每条 prompt 和回答拼起来，向右补齐，再标出哪些标签属于回答"""
    if len(prompt_strs) != len(output_strs):
        raise ValueError("Each prompt must have a corresponding output.")
    if not prompt_strs:
        return pack_prompt_and_output_ids([], [], None)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is not None and not isinstance(pad_token_id, int):
        raise TypeError("pad_token_id must be an integer.")
    #返回BatchEncoding，是transformers库里的类型
    prompt_ids = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    output_ids = tokenizer(output_strs, add_special_tokens=False)["input_ids"]
    return pack_prompt_and_output_ids(prompt_ids, output_ids, pad_token_id)


def pack_prompt_and_output_ids(
    prompt_ids: list[list[int]],
    output_ids: list[list[int]],
    pad_token_id: int | None,
) -> dict[str, torch.Tensor]:
    """Pack token IDs into shifted labels and a response mask without re-tokenizing."""
    if len(prompt_ids) != len(output_ids):
        raise ValueError("Each prompt must have a corresponding output.")
    if not prompt_ids:
        empty = torch.empty((0, 0), dtype=torch.long)
        return {"input_ids": empty, "labels": empty, "response_mask": empty.bool()}
    if pad_token_id is None:
        raise ValueError("The tokenizer must define a pad token ID.")
    if not isinstance(pad_token_id, int):
        raise TypeError("pad_token_id must be an integer.")

    sequences = [
        torch.tensor(prompt + output, dtype=torch.long)
        for prompt, output in zip(prompt_ids, output_ids, strict=True)
    ]
    tokens = pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)

    prompt_lengths = torch.tensor([len(prompt) for prompt in prompt_ids])
    sequence_lengths = torch.tensor([len(sequence) for sequence in sequences])
    label_positions = torch.arange(tokens.size(1))[1:]
    response_mask = (label_positions >= prompt_lengths[:, None]) & (label_positions < sequence_lengths[:, None])

    return {"input_ids": tokens[:, :-1], "labels": tokens[:, 1:], "response_mask": response_mask}

#计算模型给实际token的概率
def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    #执行一次模型前向
    logits = model(input_ids=input_ids).logits
    #合并前两维，再切分
    logit_chunks = logits.flatten(0, 1).split(_SCORING_CHUNK_SIZE)
    # 同样展平标签，使它与分块后的 logits 对齐。
    label_chunks = labels.reshape(-1).split(_SCORING_CHUNK_SIZE)
    needs_grad = torch.is_grad_enabled() and logits.requires_grad
    label_log_probs = []
    token_entropies = []
    for logit_chunk, label_chunk in zip(logit_chunks, label_chunks, strict=True):
        #_score_logit_chunk，给一块token位置打分
        if needs_grad:
            scored = checkpoint(
                _score_logit_chunk, logit_chunk, label_chunk, return_token_entropy,
                use_reentrant=False, preserve_rng_state=False,
            )
            log_probs, entropy = cast(tuple[torch.Tensor, torch.Tensor | None], scored)
        else:
            log_probs, entropy = _score_logit_chunk(logit_chunk, label_chunk, return_token_entropy)
        label_log_probs.append(log_probs)
        if entropy is not None:
            token_entropies.append(entropy)

    result = {"log_probs": torch.cat(label_log_probs).reshape_as(labels)}
    if return_token_entropy:
        result["token_entropy"] = torch.cat(token_entropies).reshape_as(labels)
    return result

#算每个真实标签的真实概率，上面的函数负责整个批次，这个函数负责一块
def _score_logit_chunk(
    logits: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    # 先减去每行的最大值，避免 logits 有较大的共同偏移时丢失精度。
    centered = logits - logits.detach().amax(dim=-1, keepdim=True)
    log_normalizer = centered.logsumexp(dim=-1)
    label_log_probs = centered.gather(dim=-1, index=labels[:, None]).squeeze(-1) - log_normalizer

    entropy = None
    if return_token_entropy:
        with torch.no_grad():
            # 用点积计算期望。概率为零的词元权重也为零。
            finite_logits = centered.clamp_min(torch.finfo(centered.dtype).min)
            with torch.autocast(device_type=centered.device.type, enabled=False):
                weighted_logits = torch.bmm(centered.exp().unsqueeze(1), finite_logits.unsqueeze(-1)).flatten()
            entropy = log_normalizer - weighted_logits * (-log_normalizer).exp()
    return label_log_probs, entropy

#给模型已经生成的每条完整回答打分
def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],#传进来的评分函数
    rollout_responses: list[str],#模型生成的回答列表
    repeated_ground_truths: list[str],#标准答案列表
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return raw rewards in rollout order and component means for logging.

    An empty batch returns an empty tensor and zero-valued statistics.
    """
    if len(rollout_responses) != len(repeated_ground_truths):
        raise ValueError("Each rollout response must have a corresponding ground truth.")

    scores = [
        reward_fn(response, ground_truth)
        for response, ground_truth in zip(rollout_responses, repeated_ground_truths, strict=True)
    ]
    #提取每条回答的总奖励
    raw_rewards = torch.tensor([score["reward"] for score in scores], dtype=torch.float32)
    denominator = max(len(scores), 1)
    #计算整批日志的均值
    metadata = {
        f"{component}_mean": sum(score[component] for score in scores) / denominator
        for component in ("reward", "format_reward", "answer_reward")
    }
    return raw_rewards, metadata

#把一维奖励按题目分组，算出每条回答相对于其他回答的优势，返回值为一维优势张量和用于日志的统计字典
def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Center each group's rewards and scale them by its sample standard deviation."""
    if baseline != "mean" or advantage_normalizer != "std":
        raise NotImplementedError("Only baseline='mean' with advantage_normalizer='std' is supported.")

    grouped_rewards = raw_rewards.reshape(-1, group_size)
    #每组只有一条回答时
    if group_size == 1:
        group_means = grouped_rewards
        group_stds = torch.zeros_like(group_means)
    else:
        group_stds, group_means = torch.std_mean(grouped_rewards, dim=1, keepdim=True)

    #计算优势
    zero_std_groups = group_stds == 0
    scale = (group_stds + advantage_eps).masked_fill(zero_std_groups, 1.0)
    advantages = ((grouped_rewards - group_means) / scale).masked_fill(zero_std_groups, 0.0)

    metadata = {
        "reward_min": raw_rewards.min().item(),
        "reward_max": raw_rewards.max().item(),
        "zero_std_group_fraction": zero_std_groups.float().mean().item(),#组内完全相同的题目占比
    }
    return advantages.reshape_as(raw_rewards), metadata

#计算损失
def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the unreduced on-policy loss for each token."""
    if importance_reweighting_method != "none":
        raise NotImplementedError("Only importance_reweighting_method='none' is supported.")

    advantages = raw_rewards_or_advantages.detach()
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if policy_log_probs.ndim != 2 or advantages.shape != (policy_log_probs.shape[0], 1):
        raise ValueError("Expected log-probabilities of shape (B, T) and advantages of shape (B,) or (B, 1).")

    return -advantages * policy_log_probs, {}

#把一个 microbatch 中每个 token 的策略梯度损失聚合成一个标量 loss，为了缓解显存压力
def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """Average over response tokens and then all sequences, counting empty responses as zero.

    The response mask is binary.
    """
    if loss_normalization != "sequence":
        raise NotImplementedError("Only loss_normalization='sequence' is supported.")
    if per_token_policy_gradient_loss.ndim != 2 or mask.shape != per_token_policy_gradient_loss.shape:
        raise ValueError("The per-token loss and mask must have the same shape (B, T).")

    loss_mask = mask.to(dtype=per_token_policy_gradient_loss.dtype)
    response_lengths = loss_mask.sum(dim=-1)
    masked_losses = per_token_policy_gradient_loss.masked_fill(loss_mask == 0, 0.0)
    sequence_losses = masked_losses.sum(dim=-1) / response_lengths.clamp_min(1)
    batch_size = per_token_policy_gradient_loss.shape[0]
    return sequence_losses.sum() / max(batch_size, 1)

#字符串入口
def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Tokenize string rollouts and run an on-policy GRPO update."""
    tokens = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    return grpo_train_step_from_tensors(
        model, optimizer, gradient_accumulation_steps, max_grad_norm, reward_fn,
        rollout_responses, repeated_ground_truths, group_size,
        input_ids=tokens["input_ids"], labels=tokens["labels"], response_mask=tokens["response_mask"],
        baseline=baseline, advantage_eps=advantage_eps, advantage_normalizer=advantage_normalizer,
        importance_reweighting_method=importance_reweighting_method, loss_normalization=loss_normalization,
    )


def grpo_train_step_from_tensors(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    *,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    response_mask: torch.Tensor,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    loss_normalization: Literal["sequence", "constant"] = "sequence",
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Update on-policy GRPO and measure entropy on the full rollout batch."""
    if importance_reweighting_method != "none" or loss_normalization != "sequence":
        raise NotImplementedError("The training step supports on-policy loss with sequence normalization.")
    batch_size = len(rollout_responses)
    if batch_size != len(repeated_ground_truths):
        raise ValueError("Responses and ground truths must have the same length.")
    if input_ids.ndim != 2 or input_ids.shape != labels.shape or input_ids.shape != response_mask.shape:
        raise ValueError("Input IDs, labels, and response mask must have the same shape (B, T).")
    if input_ids.size(0) != batch_size:
        raise ValueError("The token batch must have one row per rollout response.")
    if not 1 <= gradient_accumulation_steps <= batch_size:
        raise ValueError("gradient_accumulation_steps must be between 1 and the rollout batch size.")
    if group_size <= 0 or batch_size % group_size != 0:
        raise ValueError("group_size must be positive and divide the rollout batch size.")

    #回答的评分，答对还是答错
    raw_rewards, reward_metrics = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, group_metrics = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    device = next(model.parameters()).device
    response_mask = response_mask.bool()
    steps = gradient_accumulation_steps
    sequence_length = input_ids.size(1)
    # 词元维度长度为零时，没有可打分的位置。
    microbatch_widths = [0] * steps
    if sequence_length:
        positions = torch.arange(1, sequence_length + 1, device=response_mask.device)
        response_ends = torch.where(response_mask, positions, 0).amax(dim=1)
        # 微批次的掩码全为零时保留一列，使其梯度贡献为零。
        microbatch_widths = torch.stack([ends.max() for ends in response_ends.tensor_split(steps)]).clamp_min(1).tolist()
    microbatches = zip(
        input_ids.tensor_split(steps),
        labels.tensor_split(steps),
        response_mask.tensor_split(steps),
        advantages.tensor_split(steps),
        microbatch_widths,
        strict=True,
    )

    model.train()
    batch_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros_like(batch_loss)
    response_token_count = torch.zeros((), device=device, dtype=torch.long)
    did_backward = False
    grad_norm = None
    try:
        for batch_inputs, batch_labels, batch_mask, microbatch_advantages, width in microbatches:
            if width == 0:
                continue
            batch_inputs = batch_inputs[:, :width].to(device)
            batch_labels = batch_labels[:, :width].to(device)
            batch_mask = batch_mask[:, :width].to(device)
            has_advantage = bool(microbatch_advantages.any().item())
            # 优势全零的微批次只做前向，熵仍覆盖全部回答。
            with torch.set_grad_enabled(has_advantage):
                scores = get_response_log_probs(model, batch_inputs, batch_labels, return_token_entropy=True)
                if has_advantage:
                    token_loss, _ = compute_policy_gradient_loss(
                        microbatch_advantages.to(device), scores["log_probs"], importance_reweighting_method
                    )
                    microbatch_loss = aggregate_loss_across_microbatch(token_loss, batch_mask, loss_normalization)
                    # 按微批次占整批的比例加权，使各片段的损失之和等于整批均值。
                    scaled_loss = microbatch_loss * (batch_inputs.size(0) / batch_size)
                    scaled_loss.backward()
                    did_backward = True
                    batch_loss = batch_loss + scaled_loss.detach()
            entropy_sum = entropy_sum + scores["token_entropy"].masked_fill(~batch_mask, 0.0).sum()
            response_token_count = response_token_count + batch_mask.sum()

        if did_backward:
            if max_grad_norm is None:
                grads = [grad for param in model.parameters() if (grad := param.grad) is not None]
                grad_norm = torch.nn.utils.get_total_norm(grads)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)

    # 没有统计到回答词元时，熵的均值为 NaN（0 / 0）。
    token_entropy = entropy_sum / response_token_count
    metadata: dict[str, torch.Tensor | float] = {
        **group_metrics,
        **reward_metrics,
        "raw_rewards": raw_rewards,
        "advantages": advantages,
        "loss": batch_loss.item() if did_backward else float("nan"),
        "grad_norm": grad_norm.item() if grad_norm is not None else float("nan"),
        "token_entropy": token_entropy.item(),
        "optimizer_step_skipped": not did_backward,
    }
    return batch_loss, metadata
