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
    advantage_normalizer: Literal["std", "none", "mean", "pass2"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-group advantages using the requested baseline and normalizer.

    advantage_normalizer="pass2" (section 7) multiplies the mean-centered reward by the
    leave-one-out pass@2 weight (G - 1 - c) / (G - 1), where c is the number of correct
    responses in the group. For binary rewards the expected gradient is then exactly
    proportional to the gradient of pass@2 = 1 - (1 - eta)^2.
    """
    if baseline not in ("mean", "none"):
        raise ValueError(f"Unsupported baseline: {baseline!r}.")
    if advantage_normalizer not in ("std", "none", "mean", "pass2"):
        raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer!r}.")
    if baseline == "none" and advantage_normalizer == "std":
        raise ValueError("baseline='none' cannot be combined with advantage_normalizer='std'.")
    if advantage_normalizer == "pass2":
        if baseline != "mean":
            raise ValueError("advantage_normalizer='pass2' requires baseline='mean'.")
        if group_size < 2:
            raise ValueError("advantage_normalizer='pass2' requires group_size >= 2.")
        if not torch.all((raw_rewards == 0) | (raw_rewards == 1)):
            raise ValueError("advantage_normalizer='pass2' assumes binary rewards in {0, 1}.")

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
    elif advantage_normalizer == "pass2":
        #留一估计的 pass@2 权重：c 条答对时，权重为 (G-1-c)/(G-1)
        num_correct = grouped_rewards.sum(dim=1, keepdim=True)
        advantages = centered * (group_size - 1 - num_correct) / (group_size - 1)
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
    """Return the unreduced per-token policy gradient loss and auxiliary statistics."""
    if importance_reweighting_method not in ("none", "noclip", "grpo", "gspo"):
        raise ValueError(f"Unsupported importance_reweighting_method: {importance_reweighting_method!r}.")

    advantages = raw_rewards_or_advantages.detach()
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if policy_log_probs.ndim != 2 or advantages.shape != (policy_log_probs.shape[0], 1):
        raise ValueError("Expected log-probabilities of shape (B, T) and advantages of shape (B,) or (B, 1).")

    if importance_reweighting_method == "none":
        return -advantages * policy_log_probs, {}

    if old_log_probs is None or old_log_probs.shape != policy_log_probs.shape:
        raise ValueError("old_log_probs must be provided with the same shape as policy_log_probs.")
    if importance_reweighting_method == "gspo" and response_mask is None:
        raise ValueError("response_mask is required when importance_reweighting_method='gspo'.")
    if response_mask is not None and response_mask.shape != policy_log_probs.shape:
        raise ValueError("response_mask must have the same shape as policy_log_probs.")
    if importance_reweighting_method in ("grpo", "gspo") and (cliprange is None or cliprange < 0):
        raise ValueError(
            f"cliprange must be a non-negative float when importance_reweighting_method={importance_reweighting_method!r}."
        )

    log_ratio = policy_log_probs - old_log_probs.detach()
    if response_mask is not None:
        # 先把非回答位置的 log 比值置 0（使 w=1），避免 padding 位置 exp 溢出成 inf 在反向传播时产生 0 * inf = NaN。
        log_ratio = log_ratio.masked_fill(response_mask == 0, 0.0)

    if importance_reweighting_method == "noclip":
        return -advantages * torch.exp(log_ratio), {"log_ratio": log_ratio.detach()}

    assert cliprange is not None
    if importance_reweighting_method == "grpo":
        effective_log_ratio = log_ratio
    else:  # "gspo"
        assert response_mask is not None
        response_lengths = (response_mask != 0).to(dtype=log_ratio.dtype).sum(dim=-1, keepdim=True)
        # 序列级几何平均重要性权重：exp(mean_t (log π_θ - log π_0))，形状 (B, 1)；空回答长度夹到 1 避免除以 0。
        effective_log_ratio = log_ratio.sum(dim=-1, keepdim=True) / response_lengths.clamp_min(1.0)
    ratio = torch.exp(effective_log_ratio)

    unclipped = advantages * ratio
    clipped = advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    per_token_loss = -torch.minimum(unclipped, clipped)
    # 严格取到裁剪常数分支时梯度为 0：A > 0 且权重 > 1 + eps，或 A < 0 且权重 < 1 - eps。
    is_clipped = (clipped < unclipped).detach()
    log_ratio_out = effective_log_ratio.detach()
    if importance_reweighting_method == "gspo":
        per_token_loss = per_token_loss.expand_as(policy_log_probs)
        is_clipped = is_clipped.expand_as(policy_log_probs)
        log_ratio_out = log_ratio_out.expand_as(policy_log_probs)
    return per_token_loss, {"clipped": is_clipped, "log_ratio": log_ratio_out}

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
    """Tokenize string rollouts and run a GRPO update."""
    tokens = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    return grpo_train_step_from_tensors(
        model, optimizer, gradient_accumulation_steps, max_grad_norm, reward_fn,
        rollout_responses, repeated_ground_truths, group_size,
        input_ids=tokens["input_ids"], labels=tokens["labels"], response_mask=tokens["response_mask"],
        baseline=baseline, advantage_eps=advantage_eps, advantage_normalizer=advantage_normalizer,
        importance_reweighting_method=importance_reweighting_method,
        old_log_probs=old_log_probs, cliprange=cliprange,
        loss_normalization=loss_normalization, normalization_constant=normalization_constant,
    )


def _compute_microbatch_widths(response_mask: torch.Tensor, num_microbatches: int) -> list[int]:
    """Return each microbatch's minimal sequence width covering all response tokens."""
    positions = torch.arange(1, response_mask.size(1) + 1, device=response_mask.device)
    response_ends = torch.where(response_mask, positions, 0).amax(dim=1)
    # 微批次的掩码全为零时保留一列，使其梯度贡献为零。
    return torch.stack([ends.max() for ends in response_ends.tensor_split(num_microbatches)]).clamp_min(1).tolist()


def _active_microbatch_plan(
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    gradient_accumulation_steps: int,
) -> tuple[torch.Tensor, int, list[int]]:
    """Return (active_indices, active_steps, active_widths) matching training microbatches."""
    batch_size = response_mask.size(0)
    active_indices = (advantages != 0).nonzero(as_tuple=True)[0]
    active_count = active_indices.numel()
    if active_count == 0 or response_mask.size(1) == 0:
        return active_indices, 0, []
    max_microbatch_size = (batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps
    active_steps = (active_count + max_microbatch_size - 1) // max_microbatch_size
    active_response_mask = response_mask[active_indices.to(response_mask.device)]
    active_widths = _compute_microbatch_widths(active_response_mask, active_steps)
    return active_indices, active_steps, active_widths


def compute_old_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    train_batch_size: int,
    gradient_accumulation_steps: int,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """Score old log-probs with the exact minibatch, active-row, and width layout used in training."""
    if input_ids.ndim != 2 or input_ids.shape != labels.shape or input_ids.shape != response_mask.shape:
        raise ValueError("Input IDs, labels, and response mask must have the same shape (B, T).")
    rollout_batch_size, sequence_length = input_ids.shape
    if advantages.ndim != 1 or advantages.size(0) != rollout_batch_size:
        raise ValueError("advantages must have shape (B,).")
    if train_batch_size <= 0 or rollout_batch_size % train_batch_size != 0:
        raise ValueError("train_batch_size must be positive and divide the rollout batch size.")
    if not 1 <= gradient_accumulation_steps <= train_batch_size:
        raise ValueError("gradient_accumulation_steps must be between 1 and train_batch_size.")

    old_log_probs = torch.zeros((rollout_batch_size, sequence_length), dtype=torch.float32)
    if rollout_batch_size == 0 or sequence_length == 0:
        return old_log_probs

    device = next(model.parameters()).device
    response_mask = response_mask.bool()
    was_training = model.training
    # 与训练前向保持相同的 model.train() 模式以及完全相同的微批行集合与截断宽度，消除 bf16 形状漂移。
    model.train()
    try:
        with torch.no_grad():
            for mb_start in range(0, rollout_batch_size, train_batch_size):
                mb_slice = slice(mb_start, mb_start + train_batch_size)
                mb_inputs = input_ids[mb_slice]
                mb_labels = labels[mb_slice]
                mb_mask = response_mask[mb_slice]
                mb_advantages = advantages[mb_slice]
                active_indices, active_steps, active_widths = _active_microbatch_plan(
                    mb_mask, mb_advantages, gradient_accumulation_steps
                )
                if active_steps == 0:
                    continue
                active_inputs = mb_inputs[active_indices.to(mb_inputs.device)]
                active_labels = mb_labels[active_indices.to(mb_labels.device)]
                for chunk_inputs, chunk_labels, chunk_indices, width in zip(
                    active_inputs.tensor_split(active_steps),
                    active_labels.tensor_split(active_steps),
                    active_indices.tensor_split(active_steps),
                    active_widths,
                    strict=True,
                ):
                    scores = get_response_log_probs(
                        model,
                        chunk_inputs[:, :width].to(device),
                        chunk_labels[:, :width].to(device),
                        return_token_entropy=False,
                    )
                    old_log_probs[mb_start + chunk_indices.cpu(), :width] = scores["log_probs"].cpu()
    finally:
        model.train(was_training)
    return old_log_probs


def _backward_aux_sft(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    weight: float,
    num_questions: int,
    microbatch_size: int,
) -> torch.Tensor:
    """每条示范先平均续写 token 的 NLL，再按原始题目总数归一化。返回未加权的损失。"""
    device = next(model.parameters()).device
    inputs, labels, mask = batch["input_ids"], batch["labels"], batch["response_mask"].bool()
    if inputs.ndim != 2 or inputs.shape != labels.shape or inputs.shape != mask.shape:
        raise ValueError("SFT input_ids, labels and response_mask must have the same shape (B, T).")
    if not 0 < len(inputs) <= num_questions or not mask.any(dim=1).all():
        raise ValueError("Each SFT example needs a nonempty response, with at most one example per question.")
    steps = (len(inputs) + microbatch_size - 1) // microbatch_size
    widths = _compute_microbatch_widths(mask, steps)
    total = torch.zeros((), device=device)
    for ids, targets, valid, width in zip(
        inputs.tensor_split(steps), labels.tensor_split(steps), mask.tensor_split(steps), widths, strict=True
    ):
        log_probs = get_response_log_probs(model, ids[:, :width].to(device), targets[:, :width].to(device))["log_probs"]
        mean_nll = aggregate_loss_across_microbatch(-log_probs, valid[:, :width].to(device), "sequence")
        loss = mean_nll * (len(ids) / num_questions)
        (weight * loss).backward()
        total += loss.detach()
    return total


def grpo_train_step_from_tensors(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]] | None = None,
    rollout_responses: list[str] | None = None,
    repeated_ground_truths: list[str] | None = None,
    group_size: int | None = None,
    *,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor | None = None,
    sft_batch: dict[str, torch.Tensor] | None = None,
    sft_weight: float = 0.0,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """Accumulate GRPO and optional auxiliary SFT gradients before a single clip and update."""
    if importance_reweighting_method not in ("none", "noclip", "grpo", "gspo"):
        raise ValueError(f"Unsupported importance_reweighting_method: {importance_reweighting_method!r}.")
    if loss_normalization not in ("sequence", "constant"):
        raise ValueError(f"Unsupported loss_normalization: {loss_normalization!r}.")
    if loss_normalization == "constant" and (normalization_constant is None or normalization_constant <= 0):
        raise ValueError("normalization_constant must be positive when loss_normalization='constant'.")
    if input_ids.ndim != 2 or input_ids.shape != labels.shape or input_ids.shape != response_mask.shape:
        raise ValueError("Input IDs, labels, and response mask must have the same shape (B, T).")
    batch_size = input_ids.size(0)
    if not 1 <= gradient_accumulation_steps <= batch_size:
        raise ValueError("gradient_accumulation_steps must be between 1 and the batch size.")
    if importance_reweighting_method != "none":
        if old_log_probs is None or old_log_probs.shape != input_ids.shape:
            raise ValueError("old_log_probs must be provided with the same shape as input_ids.")
        if importance_reweighting_method in ("grpo", "gspo") and (cliprange is None or cliprange < 0):
            raise ValueError(
                f"cliprange must be a non-negative float when importance_reweighting_method={importance_reweighting_method!r}."
            )

    raw_rewards: torch.Tensor | None = None
    reward_metrics: dict[str, float] = {}
    group_metrics: dict[str, float] = {}
    if advantages is None:
        if reward_fn is None or rollout_responses is None or repeated_ground_truths is None or group_size is None:
            raise ValueError(
                "reward_fn, rollout_responses, repeated_ground_truths, and group_size are required when advantages is None."
            )
        if len(rollout_responses) != batch_size or len(repeated_ground_truths) != batch_size:
            raise ValueError("Responses, ground truths, and token batch must have the same length.")
        if group_size <= 0 or batch_size % group_size != 0:
            raise ValueError("group_size must be positive and divide the rollout batch size.")
        #回答的评分，答对还是答错
        raw_rewards, reward_metrics = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
        advantages, group_metrics = compute_group_normalized_rewards(
            raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
        )
    else:
        advantages = advantages.detach()
        if advantages.ndim != 1 or advantages.size(0) != batch_size:
            raise ValueError("Precomputed advantages must have shape (B,).")

    device = next(model.parameters()).device
    response_mask = response_mask.bool()
    sequence_length = input_ids.size(1)
    max_microbatch_size = (batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps

    # 序列级筛掉优势为 0 的回答，不参与反向传播；保持单次微批上限不变并按保留条数重算累积步数。
    active_mask = advantages != 0
    active_indices, active_steps, active_widths = _active_microbatch_plan(
        response_mask, advantages, gradient_accumulation_steps
    )
    active_count = active_indices.numel()
    if active_steps > 0:
        active_inputs = input_ids[active_indices.to(input_ids.device)]
        active_labels = labels[active_indices.to(labels.device)]
        active_response_mask = response_mask[active_indices.to(response_mask.device)]
        active_advantages = advantages[active_indices]
        if importance_reweighting_method != "none":
            assert old_log_probs is not None
            active_old_log_probs = old_log_probs[active_indices.to(old_log_probs.device)].tensor_split(active_steps)
        else:
            active_old_log_probs = (None,) * active_steps
        active_microbatches = zip(
            active_inputs.tensor_split(active_steps),
            active_labels.tensor_split(active_steps),
            active_response_mask.tensor_split(active_steps),
            active_advantages.tensor_split(active_steps),
            active_old_log_probs,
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
    clipped_token_count = torch.zeros((), device=device, dtype=torch.long)
    max_abs_log_ratio = torch.zeros((), device=device)
    has_log_ratio = False
    did_backward = False
    grad_norm = None
    try:
        for batch_inputs, batch_labels, batch_mask, microbatch_advantages, batch_old_log_probs, width in active_microbatches:
            batch_inputs = batch_inputs[:, :width].to(device)
            batch_labels = batch_labels[:, :width].to(device)
            batch_mask = batch_mask[:, :width].to(device)
            if batch_old_log_probs is not None:
                batch_old_log_probs = batch_old_log_probs[:, :width].to(device)
            scores = get_response_log_probs(model, batch_inputs, batch_labels, return_token_entropy=True)
            token_loss, loss_metadata = compute_policy_gradient_loss(
                microbatch_advantages.to(device),
                scores["log_probs"],
                importance_reweighting_method,
                old_log_probs=batch_old_log_probs,
                cliprange=cliprange,
                response_mask=batch_mask,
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
            if "clipped" in loss_metadata:
                clipped_token_count = clipped_token_count + (loss_metadata["clipped"] & batch_mask).sum()
            if "log_ratio" in loss_metadata and batch_mask.any():
                microbatch_max_log_ratio = loss_metadata["log_ratio"].abs().masked_fill(~batch_mask, 0.0).amax()
                max_abs_log_ratio = torch.maximum(max_abs_log_ratio, microbatch_max_log_ratio)
                has_log_ratio = True
            entropy_sum = entropy_sum + scores["token_entropy"].masked_fill(~batch_mask, 0.0).sum()
            response_token_count = response_token_count + batch_mask.sum()

        active_response_token_count = response_token_count.clone()

        # 被筛掉的序列只在 no_grad 下算熵，不产生梯度，且在 optimizer.step() 前保证与训练轮权重一致。
        with torch.no_grad():
            for batch_inputs, batch_labels, batch_mask, width in inactive_microbatches:
                batch_inputs = batch_inputs[:, :width].to(device)
                batch_labels = batch_labels[:, :width].to(device)
                batch_mask = batch_mask[:, :width].to(device)
                scores = get_response_log_probs(model, batch_inputs, batch_labels, return_token_entropy=True)
                entropy_sum = entropy_sum + scores["token_entropy"].masked_fill(~batch_mask, 0.0).sum()
                response_token_count = response_token_count + batch_mask.sum()

        grpo_loss = batch_loss
        sft_loss = torch.zeros((), device=device)
        if sft_batch is not None and sft_weight > 0:
            if group_size is None or group_size <= 0 or batch_size % group_size:
                raise ValueError("Auxiliary SFT requires a positive group_size dividing the batch size.")
            sft_loss = _backward_aux_sft(model, sft_batch, sft_weight, batch_size // group_size, max_microbatch_size)
            batch_loss = grpo_loss + sft_weight * sft_loss
            did_backward = True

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
    if importance_reweighting_method in ("grpo", "gspo") and active_steps > 0:
        clip_fraction = (clipped_token_count / response_token_count).item()
        clip_fraction_active = (clipped_token_count / active_response_token_count).item()
    else:
        clip_fraction = float("nan")
        clip_fraction_active = float("nan")
    metadata: dict[str, torch.Tensor | float] = {
        **group_metrics,
        **reward_metrics,
        "advantages": advantages,
        "loss": batch_loss.item() if did_backward else float("nan"),
        "grad_norm": grad_norm.item() if grad_norm is not None else float("nan"),
        "token_entropy": token_entropy.item(),
        "clip_fraction": clip_fraction,
        "clip_fraction_active": clip_fraction_active,
        "max_abs_log_ratio": max_abs_log_ratio.item() if has_log_ratio else float("nan"),
        "response_token_count": int(response_token_count.item()),
        "active_sequence_fraction": active_count / batch_size,
        "optimizer_step_skipped": not did_backward,
    }
    if raw_rewards is not None:
        metadata["raw_rewards"] = raw_rewards
    if sft_batch is not None:
        metadata["grpo/loss"] = grpo_loss.item()
        metadata["sft/loss"] = sft_loss.item()
    return batch_loss, metadata
