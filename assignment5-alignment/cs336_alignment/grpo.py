"""Tensor preparation, model scoring, and rewards for GRPO."""

from collections.abc import Callable
from typing import cast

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
        empty = torch.empty((0, 0), dtype=torch.long)
        return {"input_ids": empty, "labels": empty, "response_mask": empty.bool()}

    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int):
        raise ValueError("The tokenizer must define an integer pad token ID.")

    #返回BatchEncoding，是transformers库里的类型
    prompt_ids = tokenizer(prompt_strs, add_special_tokens=False)["input_ids"]
    output_ids = tokenizer(output_strs, add_special_tokens=False)["input_ids"]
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
    #没计算分数的lable，同样展平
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
    # Center first so subtracting the normalizer remains accurate for large common offsets.
    centered = logits - logits.detach().amax(dim=-1, keepdim=True)
    log_normalizer = centered.logsumexp(dim=-1)
    label_log_probs = centered.gather(dim=-1, index=labels[:, None]).squeeze(-1) - log_normalizer

    entropy = None
    if return_token_entropy:
        with torch.no_grad():
            # Compute the expectation as a dot product. Impossible tokens have zero weight.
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
