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
    """Compute per-group advantages using the requested baseline and normalizer."""
    if baseline not in ("mean", "none"):
        raise ValueError(f"Unsupported baseline: {baseline!r}.")
    if advantage_normalizer not in ("std", "none", "mean"):
        raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer!r}.")
    if baseline == "none" and advantage_normalizer == "std":
        raise ValueError("baseline='none' cannot be combined with advantage_normalizer='std'.")

    grouped_rewards = raw_rewards.reshape(-1, group_size)
    #每组只有一条回答时
    if group_size == 1:
        group_means = grouped_rewards
        group_stds = torch.zeros_like(group_means)
    else:
        group_stds, group_means = torch.std_mean(grouped_rewards, dim=1, keepdim=True)

    #计算优势
    zero_std_groups = group_stds == 0
    centered = grouped_rewards - group_means if baseline == "mean" else grouped_rewards

    if advantage_normalizer == "none":
        advantages = centered.clone()
    else:
        scale = (group_stds if advantage_normalizer == "std" else group_means) + advantage_eps
        advantages = centered / scale

    if baseline == "mean":
        advantages = advantages.masked_fill(zero_std_groups, 0.0)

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
    """Aggregate masked per-token losses via sequence averaging or constant normalization.

    The response mask is binary.
    """
    if loss_normalization not in ("sequence", "constant"):
        raise ValueError(f"Unsupported loss_normalization: {loss_normalization!r}.")
    if per_token_policy_gradient_loss.ndim != 2 or mask.shape != per_token_policy_gradient_loss.shape:
        raise ValueError("The per-token loss and mask must have the same shape (B, T).")

    masked_losses = per_token_policy_gradient_loss.masked_fill(mask == 0, 0.0)
    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError("normalization_constant must be positive when loss_normalization='constant'.")
        return masked_losses.sum() / normalization_constant

    response_lengths = mask.to(dtype=per_token_policy_gradient_loss.dtype).sum(dim=-1)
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
        importance_reweighting_method=importance_reweighting_method,
        loss_normalization=loss_normalization, normalization_constant=normalization_constant,
    )


def _compute_microbatch_widths(response_mask: torch.Tensor, num_microbatches: int) -> list[int]:
    """Return each microbatch's minimal sequence width covering all response tokens."""
    positions = torch.arange(1, response_mask.size(1) + 1, device=response_mask.device)
    response_ends = torch.where(response_mask, positions, 0).amax(dim=1)
    # 微批次的掩码全为零时保留一列，使其梯度贡献为零。
    return torch.stack([ends.max() for ends in response_ends.tensor_split(num_microbatches)]).clamp_min(1).tolist()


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
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Update on-policy GRPO (pruning zero-advantage sequences from backward) and measure full-batch entropy."""
    if importance_reweighting_method != "none":
        raise NotImplementedError("Only importance_reweighting_method='none' is supported.")
    if loss_normalization not in ("sequence", "constant"):
        raise ValueError(f"Unsupported loss_normalization: {loss_normalization!r}.")
    if loss_normalization == "constant" and (normalization_constant is None or normalization_constant <= 0):
        raise ValueError("normalization_constant must be positive when loss_normalization='constant'.")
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
    sequence_length = input_ids.size(1)
    max_microbatch_size = (batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps

    # 序列级筛掉优势为 0 的回答，不参与反向传播；保持单次微批上限不变并按保留条数重算累积步数。
    active_mask = advantages != 0
    active_count = int(active_mask.sum().item())
    if active_count > 0 and sequence_length > 0:
        active_inputs = input_ids[active_mask.to(input_ids.device)]
        active_labels = labels[active_mask.to(labels.device)]
        active_response_mask = response_mask[active_mask.to(response_mask.device)]
        active_advantages = advantages[active_mask]
        active_steps = (active_count + max_microbatch_size - 1) // max_microbatch_size
        active_widths = _compute_microbatch_widths(active_response_mask, active_steps)
        active_microbatches = zip(
            active_inputs.tensor_split(active_steps),
            active_labels.tensor_split(active_steps),
            active_response_mask.tensor_split(active_steps),
            active_advantages.tensor_split(active_steps),
            active_widths,
            strict=True,
        )
    else:
        active_microbatches = ()

    # 被筛掉的序列按同样上限切分，在 no_grad 下只做前向以补齐整批熵统计。
    inactive_mask = ~active_mask
    inactive_count = batch_size - active_count
    if inactive_count > 0 and sequence_length > 0:
        inactive_inputs = input_ids[inactive_mask.to(input_ids.device)]
        inactive_labels = labels[inactive_mask.to(labels.device)]
        inactive_response_mask = response_mask[inactive_mask.to(response_mask.device)]
        inactive_steps = (inactive_count + max_microbatch_size - 1) // max_microbatch_size
        inactive_widths = _compute_microbatch_widths(inactive_response_mask, inactive_steps)
        inactive_microbatches = zip(
            inactive_inputs.tensor_split(inactive_steps),
            inactive_labels.tensor_split(inactive_steps),
            inactive_response_mask.tensor_split(inactive_steps),
            inactive_widths,
            strict=True,
        )
    else:
        inactive_microbatches = ()

    model.train()
    batch_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros_like(batch_loss)
    response_token_count = torch.zeros((), device=device, dtype=torch.long)
    did_backward = False
    grad_norm = None
    try:
        for batch_inputs, batch_labels, batch_mask, microbatch_advantages, width in active_microbatches:
            batch_inputs = batch_inputs[:, :width].to(device)
            batch_labels = batch_labels[:, :width].to(device)
            batch_mask = batch_mask[:, :width].to(device)
            scores = get_response_log_probs(model, batch_inputs, batch_labels, return_token_entropy=True)
            token_loss, _ = compute_policy_gradient_loss(
                microbatch_advantages.to(device), scores["log_probs"], importance_reweighting_method
            )
            microbatch_loss = aggregate_loss_across_microbatch(
                token_loss, batch_mask, loss_normalization, normalization_constant
            )
            if loss_normalization == "sequence":
                # sequence 模式先对微批次序列求均值，需乘微批次大小 / 原始 batch_size 拼回整批均值。
                scaled_loss = microbatch_loss * (batch_inputs.size(0) / batch_size)
            else:
                # constant 模式已除以整批共用常数 Z，各微批次直接相加即为整批损失。
                scaled_loss = microbatch_loss
            scaled_loss.backward()
            did_backward = True
            batch_loss = batch_loss + scaled_loss.detach()
            entropy_sum = entropy_sum + scores["token_entropy"].masked_fill(~batch_mask, 0.0).sum()
            response_token_count = response_token_count + batch_mask.sum()

        # 被筛掉的序列只在 no_grad 下算熵，不产生梯度，且在 optimizer.step() 前保证与训练轮权重一致。
        with torch.no_grad():
            for batch_inputs, batch_labels, batch_mask, width in inactive_microbatches:
                batch_inputs = batch_inputs[:, :width].to(device)
                batch_labels = batch_labels[:, :width].to(device)
                batch_mask = batch_mask[:, :width].to(device)
                scores = get_response_log_probs(model, batch_inputs, batch_labels, return_token_entropy=True)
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

    # 熵覆盖整批全部回答词元；没有统计到回答词元时，熵的均值为 NaN（0 / 0）。
    token_entropy = entropy_sum / response_token_count
    metadata: dict[str, torch.Tensor | float] = {
        **group_metrics,
        **reward_metrics,
        "raw_rewards": raw_rewards,
        "advantages": advantages,
        "loss": batch_loss.item() if did_backward else float("nan"),
        "grad_norm": grad_norm.item() if grad_norm is not None else float("nan"),
        "token_entropy": token_entropy.item(),
        "active_sequence_fraction": active_count / batch_size,
        "optimizer_step_skipped": not did_backward,
    }
    return batch_loss, metadata
