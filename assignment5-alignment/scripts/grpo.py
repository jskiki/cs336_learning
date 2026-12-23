"""读取配置和数据、加载和同步模型、生成和整理回答、执行训练、跑验证、写日志"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer

ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "cs336_alignment/prompts"
DEFAULT_VLLM_GPU_MEMORY_UTILIZATION = 0.8
RewardFunction = Callable[[str, str], dict[str, float]]
ROLLOUT_COLUMNS = ("question", "response", "ground_truth", "reward", "format_reward", "answer_reward", "finish_reason")


def make_parser(*, require_run_name: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--prompt", default="r1_zero", help="Prompt name or path to a template file")
    parser.add_argument("--train-path", type=Path, default=Path("data/gsm8k/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/gsm8k/test.jsonl"))
    parser.add_argument("--n-train", type=int, default=6400)
    parser.add_argument("--n-val", type=int, default=1024)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument(
        "--train-batch-size",
        type=int,
        help="Training batch size per optimizer step (defaults to --rollout-batch-size)",
    )
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=64)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--baseline", choices=("mean", "none"), default="mean")
    parser.add_argument("--advantage-normalizer", choices=("std", "none", "mean", "pass2"), default="std")
    parser.add_argument("--importance-reweighting-method", choices=("none", "noclip", "grpo", "gspo"), default="none")
    parser.add_argument(
        "--cliprange",
        type=float,
        help="Clip parameter epsilon for --importance-reweighting-method grpo or gspo",
    )
    parser.add_argument("--loss-normalization", choices=("sequence", "constant"), default="sequence")
    parser.add_argument(
        "--normalization-constant",
        type=int,
        help="Constant normalizer Z for --loss-normalization constant (defaults to train_batch_size * max_tokens)",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float,
                        help=f"vLLM memory fraction (default for new runs: {DEFAULT_VLLM_GPU_MEMORY_UTILIZATION})")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-n", type=int, default=1,
                        help="Samples per validation question; n > 1 also logs unbiased pass@k for k = 1, 2, 4, ... <= n")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--guide-all-wrong", action="store_true",
                       help="组内回答全错时，把最后一条换成 GSM8K 示范答案")
    modes.add_argument("--sft-all-wrong", action="store_true",
                       help="保留原始 rollout，对全错组的示范答案单独计算辅助 SFT 损失")
    parser.add_argument("--sft-weight", type=float, default=0.31, help="辅助 SFT 初始权重")
    parser.add_argument("--sft-schedule", choices=("linear", "constant", "cutoff"), default="linear",
                        help="辅助 SFT 权重策略：线性退火、全程恒定或到指定步停止")
    parser.add_argument("--sft-steps", type=int, default=60, help="linear/cutoff 的结束步（不含）")
    parser.add_argument("--guide-until-step", type=int,
                        help="只在 rollout_step < 这个值时注入示范答案，之后变回普通 GRPO（默认整个训练都注入）")
    parser.add_argument("--checkpoint-every", type=int, help="Checkpoint interval (defaults to --eval-every)")
    parser.add_argument("--log-rollouts-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", required=require_run_name)
    parser.add_argument("--resume", action="store_true", help="Resume the named run from its latest checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/grpo"), help="Parent directory for runs")
    parser.add_argument("--wandb-project", default="cs336-a5-grpo")
    parser.add_argument("--wandb-group", help="Optional W&B group for runs in the same experiment")
    return parser


def read_dataset(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8") as source:
        examples = [json.loads(line) for line in source]
    return [(item["question"], item["answer"].rsplit("####", 1)[1].strip()) for item in examples]


def resolve_prompt(name: str) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    if name == "r1_zero_three_shot":
        name = "r1_zero_three_shot_gsm8k"
    return PROMPT_DIR / (name if name.endswith(".prompt") else f"{name}.prompt")


def new_run_name(seed: int) -> str:
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f")
    return f"grpo-{stamp}-seed{seed}"


def write_rows(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def commit_run_outputs(run_dir: Path) -> None:
    if os.environ.get("MODAL_IS_REMOTE") == "1" and run_dir.resolve().is_relative_to(Path("/root/outputs").resolve()):
        from cs336_alignment.modal_utils import outputs_volume

        outputs_volume.commit()
        print("Committed the Modal output volume.", flush=True)


def save_checkpoint(
    run_dir: Path,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    validation_metrics: dict[str, float],
) -> float:
    import torch

    started = perf_counter()
    device = next(policy.parameters()).device
    state = {
        "step": step,
        "validation_metrics": validation_metrics,
        "metrics_bytes": (run_dir / "metrics.jsonl").stat().st_size,
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    path = run_dir / "checkpoint.pt"
    temporary_path = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {path.name} at rollout step {step}.", flush=True)
    commit_run_outputs(run_dir)
    return perf_counter() - started


def cleanup_checkpoint(run_dir: Path) -> None:
    paths = [path for name in ("checkpoint.pt", "checkpoint.tmp") if (path := run_dir / name).exists()]
    if paths:
        for path in paths:
            path.unlink(missing_ok=True)
        commit_run_outputs(run_dir)


def save_final_model(
    run_dir: Path,
    policy: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    step: int,
    validation_metrics: dict[str, float],
) -> None:
    final_model = run_dir / "final_model"
    with TemporaryDirectory(prefix=".final-model-", dir=run_dir) as staging_dir:
        staged_model = Path(staging_dir) / "final_model"
        policy.save_pretrained(staged_model)
        tokenizer.save_pretrained(staged_model)
        result = {"rollout_step": step, "validation_metrics": validation_metrics}
        (run_dir / "completed.tmp").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged_model.rename(final_model)
    print(f"Saved final model and tokenizer to {final_model}.", flush=True)
    mark_completed(run_dir)


def mark_completed(run_dir: Path) -> None:
    marker = run_dir / "completed.json"
    temporary_path = marker.with_suffix(".tmp")
    if temporary_path.is_file():
        # 先提交最终权重和指标，再发布完成标记。中断后可以用 completed.tmp 继续收尾。
        commit_run_outputs(run_dir)
        temporary_path.replace(marker)
    elif not marker.is_file():
        raise FileNotFoundError(f"Missing completion metadata in {run_dir}.")
    commit_run_outputs(run_dir)
    cleanup_checkpoint(run_dir)


def rollout_row(question: str, truth: str, completion: VLLMCompletion, rewards: dict[str, float]) -> dict:
    return {
        "question": question,
        "response": completion.text,
        "ground_truth": truth,
        "finish_reason": completion.finish_reason,
        "response_token_count": len(completion.token_ids),
        **rewards,
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def build_guide_tables(
    train_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int,
) -> tuple[dict[str, str], dict[str, list[int]]]:
    """构建「题目 -> 示范答案文本 / token_ids」查表，并校验长度不超过 max_tokens。"""
    from cs336_alignment.sft_data import format_reference, read_dataset_with_solutions

    examples = read_dataset_with_solutions(train_path)
    references = [format_reference(solution) for _, _, solution in examples]
    encoded = tokenizer(references, add_special_tokens=False)["input_ids"]
    guide_texts: dict[str, str] = {}
    guide_ids: dict[str, list[int]] = {}
    for (question, _, _), reference, token_ids in zip(examples, references, encoded, strict=True):
        if len(token_ids) > max_tokens:
            raise ValueError(
                f"示范答案长度 {len(token_ids)} 超过 max_tokens={max_tokens}（截断 </answer> 会导致奖励归零）。"
            )
        guide_texts[question] = reference
        guide_ids[question] = token_ids
    return guide_texts, guide_ids


def select_guide_indices(rewards: Sequence[float], group_size: int) -> list[int]:
    """返回需要替换的位置：每个全错的组选最后一条。"""
    if group_size <= 0:
        raise ValueError("group_size 必须为正整数。")
    if len(rewards) % group_size != 0:
        raise ValueError(f"rewards 长度 ({len(rewards)}) 不能被 group_size ({group_size}) 整除。")
    indices: list[int] = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        # 组内只要有一条奖励为 1，就不替换；全错时选该组最后一条。
        if not any(reward == 1 for reward in group):
            indices.append(start + group_size - 1)
    return indices


def apply_guidance(
    texts: Sequence[str],
    token_ids: Sequence[list[int]],
    indices: Sequence[int],
    guide_texts: Sequence[str],
    guide_ids: Sequence[list[int]],
) -> tuple[list[str], list[list[int]]]:
    """返回替换后的新列表（不修改输入），同时替换文本和 token_ids。"""
    if len(texts) != len(token_ids):
        raise ValueError("texts 与 token_ids 长度必须一致。")
    if len(guide_texts) != len(indices) or len(guide_ids) != len(indices):
        raise ValueError("guide_texts、guide_ids 与 indices 长度必须一致。")
    new_texts = list(texts)
    new_ids = list(token_ids)
    for index, guide_text, guide_token_ids in zip(indices, guide_texts, guide_ids, strict=True):
        if not 0 <= index < len(new_texts):
            raise IndexError(f"替换位置 {index} 超出范围 [0, {len(new_texts)})。")
        new_texts[index] = guide_text
        new_ids[index] = list(guide_token_ids)
    return new_texts, new_ids


def guide_active(guide_all_wrong: bool, guide_until_step: int | None, step: int) -> bool:
    """这一步是否注入示范答案：开关打开，且没有设上限或 step 小于上限。"""
    return guide_all_wrong and (guide_until_step is None or step < guide_until_step)


def sft_weight_at_step(args: argparse.Namespace, step: int) -> float:
    """按绝对 rollout 步数退火，断点恢复后不重置。"""
    if not args.sft_all_wrong:
        return 0.0
    if args.sft_schedule == "constant":
        return args.sft_weight
    if step >= args.sft_steps:
        return 0.0
    if args.sft_schedule == "cutoff":
        return args.sft_weight
    return args.sft_weight * (1 - step / args.sft_steps)


def prepare_sft_batch(
    pre_rewards: torch.Tensor,
    group_size: int,
    prompt_ids: list[list[int]],
    repeated_examples: Sequence[tuple[str, str]],
    guide_ids: dict[str, list[int]],
    pad_token_id: int,
) -> dict[str, torch.Tensor] | None:
    """每个全错组取一次原始 prompt 和参考解答，独立打包，不替换 rollout。"""
    from cs336_alignment.grpo import pack_prompt_and_output_ids

    indices = select_guide_indices(pre_rewards.tolist(), group_size)
    if not indices:
        return None
    return pack_prompt_and_output_ids(
        [prompt_ids[i] for i in indices],
        [guide_ids[repeated_examples[i][0]] for i in indices],
        pad_token_id,
    )


def prepare_guided_rollouts(
    texts: Sequence[str],
    token_ids: Sequence[list[int]],
    repeated_examples: Sequence[tuple[str, str]],
    pre_rewards: Sequence[float],
    group_size: int,
    *,
    guide_all_wrong: bool,
    guide_texts: dict[str, str] | None = None,
    guide_ids: dict[str, list[int]] | None = None,
) -> tuple[list[str], list[list[int]], list[int]]:
    """按开关决定是否对全错组注入示范答案；开关关闭时不调用选点函数且保持原数据不变。"""
    if not guide_all_wrong:
        return list(texts), list(token_ids), []
    if guide_texts is None or guide_ids is None:
        raise ValueError("开启 guide_all_wrong 时必须提供 guide_texts 与 guide_ids。")
    injected = select_guide_indices(pre_rewards, group_size)
    injected_questions = [repeated_examples[index][0] for index in injected]
    guided_texts, guided_ids = apply_guidance(
        texts,
        token_ids,
        injected,
        [guide_texts[question] for question in injected_questions],
        [guide_ids[question] for question in injected_questions],
    )
    return guided_texts, guided_ids, injected


def evaluate(
    server: VLLMServer,
    examples: list[tuple[str, str]],
    prompts: list[str],
    reward_fn: RewardFunction,
    sampling: dict,
    output_path: Path,
    eval_n: int = 1,
) -> dict[str, float]:
    completions = server.generate_completions(prompts, {**sampling, "n": eval_n, "seed": 0})
    if len(completions) != len(examples) * eval_n:
        raise RuntimeError(f"Expected {len(examples) * eval_n} validation completions, got {len(completions)}.")
    # 补全按题目连续排列：第 i 道题的 eval_n 条回答在 [i * eval_n, (i + 1) * eval_n)。
    rows = [
        rollout_row(*examples[index // eval_n], result, reward_fn(result.text, examples[index // eval_n][1]))
        for index, result in enumerate(completions)
    ]
    write_rows(output_path, rows)
    metrics = {
        "val/reward": mean(row["reward"] for row in rows),
        "val/format_reward": mean(row["format_reward"] for row in rows),
        "val/mean_response_length": mean(row["response_token_count"] for row in rows),
        "val/truncation_fraction": mean(row["finish_reason"] == "length" for row in rows),
    }
    if eval_n > 1:
        correct_counts = [
            sum(row["reward"] == 1 for row in rows[start : start + eval_n])
            for start in range(0, len(rows), eval_n)
        ]
        k = 1
        while k <= eval_n:
            metrics[f"val/pass@{k}"] = mean(pass_at_k(eval_n, c, k) for c in correct_counts)
            k *= 2
    return metrics


def check_prompt_groups(
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    completions: list[VLLMCompletion],
    group_size: int,
) -> list[list[int]]:
    if len(completions) != len(prompts) * group_size:
        raise RuntimeError(f"Expected {len(prompts) * group_size} rollouts, got {len(completions)}.")

    # 用返回的 prompt token 作训练输入，用本地分词核对每组属于哪一道题。
    local_prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    prompt_ids = []
    for index, (prompt, local_ids) in enumerate(zip(prompts, local_prompt_ids, strict=True)):
        group = completions[index * group_size : (index + 1) * group_size]
        server_ids = group[0].prompt_token_ids
        if not server_ids or any(item.prompt_token_ids != server_ids for item in group):
            raise RuntimeError(f"Missing or inconsistent vLLM prompt token IDs in group {index}.")
        if server_ids != local_ids and server_ids != tokenizer.encode(prompt, add_special_tokens=True):
            raise RuntimeError(f"vLLM returned unexpected prompt token IDs for group {index}.")
        prompt_ids.extend([server_ids] * group_size)
    return prompt_ids


def audit_rollout_tokens(tokenizer: PreTrainedTokenizerBase, completions: list[VLLMCompletion]) -> dict[str, float]:
    decoded = tokenizer.batch_decode(
        [item.token_ids for item in completions], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    pairs = list(zip(decoded, completions, strict=True))
    for index, (text, item) in enumerate(pairs[:3]):
        print(f"Token audit {index}: decode_tail={text[-120:]!r} text_tail={item.text[-120:]!r}", flush=True)
    results = {
        "audit/decode_prefix_mismatch_fraction": mean(not text.startswith(item.text) for text, item in pairs),
        "audit/answer_tag_mismatch_fraction": mean(
            ("</answer>" in text) != ("</answer>" in item.text) for text, item in pairs
        ),
    }
    print(f"Token audit: {len(completions)} rollouts in verified prompt order, {results}", flush=True)
    return results


def run_rollout_updates(
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    responses: list[str],
    truths: list[str],
    reward_fn: RewardFunction,
    *,
    group_size: int,
    train_batch_size: int,
    grad_accum: int,
    max_grad_norm: float | None,
    baseline: str,
    advantage_normalizer: str,
    importance_reweighting_method: str,
    cliprange: float | None,
    loss_normalization: str,
    normalization_constant: int | None,
    shuffle_seed: int,
    sft_batch: dict[str, torch.Tensor] | None = None,
    sft_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | bool | int]]:
    import torch

    from cs336_alignment.grpo import (
        compute_group_normalized_rewards,
        compute_old_log_probs,
        compute_rollout_rewards,
        grpo_train_step_from_tensors,
    )

    rollout_batch_size = len(responses)
    raw_rewards, reward_metrics = compute_rollout_rewards(reward_fn, responses, truths)
    advantages, group_metrics = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline=baseline, advantage_normalizer=advantage_normalizer
    )

    num_minibatches = rollout_batch_size // train_batch_size
    if sft_batch is not None and num_minibatches != 1:
        raise ValueError("辅助 SFT 和整批 GRPO 必须共用一次 optimizer.step()。")
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    response_mask = batch["response_mask"]
    train_advantages = advantages
    if num_minibatches > 1:
        generator = torch.Generator().manual_seed(shuffle_seed)
        perm = torch.randperm(rollout_batch_size, generator=generator)
        input_ids = input_ids[perm]
        labels = labels[perm]
        response_mask = response_mask[perm]
        train_advantages = train_advantages[perm]

    # 先打乱，再按与训练完全相同的 minibatch / active 筛选 / 截断宽度计算 old_log_probs，
    # 消除 bf16 下批次组成与宽度不同引起的 log w 数值漂移（避免 GSPO ε=3e-4 在首份假裁剪）。
    old_log_probs = None
    if importance_reweighting_method != "none":
        old_log_probs = compute_old_log_probs(
            policy,
            input_ids,
            labels,
            response_mask,
            train_batch_size=train_batch_size,
            gradient_accumulation_steps=grad_accum,
            advantages=train_advantages,
        )

    step_metrics_list = []
    for mb_start in range(0, rollout_batch_size, train_batch_size):
        mb_slice = slice(mb_start, mb_start + train_batch_size)
        _, mb_metrics = grpo_train_step_from_tensors(
            policy,
            optimizer,
            grad_accum,
            max_grad_norm,
            input_ids=input_ids[mb_slice],
            labels=labels[mb_slice],
            response_mask=response_mask[mb_slice],
            advantages=train_advantages[mb_slice],
            group_size=group_size,
            sft_batch=sft_batch,
            sft_weight=sft_weight,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=old_log_probs[mb_slice] if old_log_probs is not None else None,
            cliprange=cliprange,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )
        step_metrics_list.append(mb_metrics)

    losses = [float(m["loss"]) for m in step_metrics_list if math.isfinite(float(m["loss"]))]
    grad_norms = [float(m["grad_norm"]) for m in step_metrics_list if math.isfinite(float(m["grad_norm"]))]
    clip_fractions = [float(m["clip_fraction"]) for m in step_metrics_list if math.isfinite(float(m["clip_fraction"]))]
    clip_fractions_active = [
        float(m["clip_fraction_active"]) for m in step_metrics_list if math.isfinite(float(m["clip_fraction_active"]))
    ]
    # 首个实际执行更新的 minibatch 仍处于未更新权重 θ_0，用于检验 bf16 / flash-attn 下 w≈1 与是否存在假裁剪。
    first_executed = next((m for m in step_metrics_list if not bool(m["optimizer_step_skipped"])), None)
    clip_fraction_first = float(first_executed["clip_fraction_active"]) if first_executed is not None else float("nan")
    max_abs_log_ratio_first = float(first_executed["max_abs_log_ratio"]) if first_executed is not None else float("nan")
    total_response_tokens = sum(int(m["response_token_count"]) for m in step_metrics_list)
    if total_response_tokens > 0:
        token_entropy = (
            sum(
                float(m["token_entropy"]) * int(m["response_token_count"])
                for m in step_metrics_list
                if int(m["response_token_count"]) > 0
            )
            / total_response_tokens
        )
    else:
        token_entropy = float("nan")
    num_optimizer_steps = sum(not bool(m["optimizer_step_skipped"]) for m in step_metrics_list)

    summary: dict[str, float | bool | int] = {
        **group_metrics,
        **reward_metrics,
        "loss": mean(losses) if losses else float("nan"),
        "loss_max": max(losses) if losses else float("nan"),
        "grad_norm": mean(grad_norms) if grad_norms else float("nan"),
        "grad_norm_max": max(grad_norms) if grad_norms else float("nan"),
        "clip_fraction": mean(clip_fractions) if clip_fractions else float("nan"),
        "clip_fraction_max": max(clip_fractions) if clip_fractions else float("nan"),
        "clip_fraction_active": mean(clip_fractions_active) if clip_fractions_active else float("nan"),
        "clip_fraction_active_max": max(clip_fractions_active) if clip_fractions_active else float("nan"),
        "clip_fraction_first": clip_fraction_first,
        "max_abs_log_ratio_first": max_abs_log_ratio_first,
        "token_entropy": token_entropy,
        "active_sequence_fraction": (advantages != 0).float().mean().item(),
        "train/num_optimizer_steps": num_optimizer_steps,
        "optimizer_step_skipped": num_optimizer_steps == 0,
    }
    if sft_batch is not None:
        summary["sft/loss"] = float(step_metrics_list[0]["sft/loss"])
        summary["grpo/loss"] = float(step_metrics_list[0]["grpo/loss"])
    return raw_rewards, summary


def train(args: argparse.Namespace) -> Path:
    import torch
    import wandb  # pyright: ignore[reportMissingImports]

    from cs336_alignment.checkpoint import get_model_and_tokenizer
    from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
    from cs336_alignment.grpo import (
        compute_group_normalized_rewards,
        compute_rollout_rewards,
        pack_prompt_and_output_ids,
    )
    from cs336_alignment.vllm_utils import VLLMServer

    if args.group_size <= 0 or args.rollout_batch_size % args.group_size:
        raise ValueError("group-size must be positive and divide rollout-batch-size.")
    train_batch_size = args.rollout_batch_size if args.train_batch_size is None else args.train_batch_size
    if train_batch_size <= 0 or args.rollout_batch_size % train_batch_size:
        raise ValueError("train-batch-size must be positive and divide rollout-batch-size.")
    if not 1 <= args.grad_accum <= train_batch_size:
        raise ValueError("grad-accum must be between 1 and train-batch-size.")
    checkpoint_every = args.eval_every if args.checkpoint_every is None else args.checkpoint_every
    if min(args.n_steps, args.n_val, args.eval_every, checkpoint_every, args.log_rollouts_every, args.max_tokens) <= 0:
        raise ValueError("Step counts and validation, checkpoint, generation, and logging settings must be positive.")
    if args.baseline == "none" and args.advantage_normalizer == "std":
        raise ValueError("--baseline none cannot be combined with --advantage-normalizer std.")
    if args.advantage_normalizer == "pass2" and args.baseline != "mean":
        raise ValueError("--advantage-normalizer pass2 requires --baseline mean.")
    if args.eval_n < 1:
        raise ValueError("--eval-n must be at least 1.")
    if args.importance_reweighting_method in ("grpo", "gspo"):
        if args.cliprange is None or args.cliprange < 0:
            raise ValueError(
                f"--cliprange must be a non-negative float when --importance-reweighting-method is {args.importance_reweighting_method!r}."
            )
    elif args.cliprange is not None:
        raise ValueError("--cliprange is only valid with --importance-reweighting-method 'grpo' or 'gspo'.")
    if args.loss_normalization == "constant":
        normalization_constant = (
            train_batch_size * args.max_tokens
            if args.normalization_constant is None
            else args.normalization_constant
        )
        if normalization_constant <= 0:
            raise ValueError("normalization-constant must be positive.")
    else:
        if args.normalization_constant is not None:
            raise ValueError("--normalization-constant is only valid with --loss-normalization constant.")
        normalization_constant = None
    num_minibatches = args.rollout_batch_size // train_batch_size
    questions_per_step = args.rollout_batch_size // args.group_size
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_examples = read_dataset(args.train_path)
    val_examples = read_dataset(args.val_path)
    if not args.n_steps * questions_per_step <= args.n_train <= len(train_examples):
        raise ValueError("n-train must cover every rollout step without replacement and fit the training file.")
    if args.n_val > len(val_examples):
        raise ValueError("n-val exceeds the validation file size.")
    random.shuffle(train_examples)
    train_examples = train_examples[: args.n_train]
    val_examples = val_examples[: args.n_val]

    prompt_path = resolve_prompt(args.prompt)
    template = prompt_path.read_text(encoding="utf-8")
    val_prompts = [template.format(question=question) for question, _ in val_examples]
    question_only = prompt_path.stem == "question_only"
    if args.guide_all_wrong and question_only:
        raise ValueError("--guide-all-wrong 仅支持 r1_zero 系列提示词。")
    if args.sft_all_wrong:
        if question_only:
            raise ValueError("--sft-all-wrong 仅支持 r1_zero 系列提示词。")
        if num_minibatches != 1:
            raise ValueError("--sft-all-wrong 要求 train-batch-size 等于 rollout-batch-size。")
        if args.baseline != "mean" or args.loss_normalization != "sequence":
            raise ValueError("--sft-all-wrong 要求 --baseline mean 和 --loss-normalization sequence。")
        if not math.isfinite(args.sft_weight) or args.sft_weight < 0 or args.sft_steps <= 0:
            raise ValueError("sft-weight 必须为有限非负数，sft-steps 必须为正整数。")
    if args.guide_until_step is not None:
        if not args.guide_all_wrong:
            raise ValueError("--guide-until-step 需要同时开启 --guide-all-wrong。")
        if args.guide_until_step <= 0:
            raise ValueError("--guide-until-step 必须为正整数。")
    reward_fn = question_only_reward_fn if question_only else r1_zero_reward_fn
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens}
    if not question_only:
        sampling.update(stop=["</answer>"], include_stop_str_in_output=True)

    if args.resume and not args.run_name:
        raise ValueError("--resume requires the original --run-name.")
    run_name = args.run_name or new_run_name(args.seed)
    run_dir = args.output_dir / run_name
    metrics_path = run_dir / "metrics.jsonl"
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "checkpoint.pt"
    completed_path = run_dir / "completed.json"
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    config.update(
        run_name=run_name,
        questions_per_step=questions_per_step,
        checkpoint_every=checkpoint_every,
        train_batch_size=train_batch_size,
        normalization_constant=normalization_constant,
    )
    start_step = 0
    checkpoint = None
    gpu_memory_utilization = args.vllm_gpu_memory_utilization
    if args.resume:
        final_model_exists = (run_dir / "final_model").is_dir()
        if not checkpoint_path.is_file() and not final_model_exists:
            if completed_path.is_file():
                raise FileNotFoundError(f"Run {run_name} has a completion marker but no final model or checkpoint in {run_dir}.")
            raise FileNotFoundError(
                f"No checkpoint in {run_dir}. Start again without --resume using a new --run-name, "
                "or move the incomplete run directory aside first."
            )
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        saved_config.setdefault("checkpoint_every", saved_config["eval_every"])
        saved_config.setdefault("vllm_gpu_memory_utilization", 0.9)
        saved_config.setdefault("train_batch_size", saved_config["rollout_batch_size"])
        saved_config.setdefault("baseline", "mean")
        saved_config.setdefault("advantage_normalizer", "std")
        saved_config.setdefault("importance_reweighting_method", "none")
        saved_config.setdefault("cliprange", None)
        saved_config.setdefault("loss_normalization", "sequence")
        saved_config.setdefault("normalization_constant", None)
        saved_config.setdefault("eval_n", 1)
        saved_config.setdefault("guide_all_wrong", False)
        saved_config.setdefault("guide_until_step", None)
        saved_config.setdefault("sft_all_wrong", False)
        saved_config.setdefault("sft_weight", 0.31)
        saved_config.setdefault("sft_schedule", "linear")
        saved_config.setdefault("sft_steps", 60)
        if gpu_memory_utilization is None:
            gpu_memory_utilization = saved_config["vllm_gpu_memory_utilization"]
        config["vllm_gpu_memory_utilization"] = gpu_memory_utilization
        differences = [key for key in config if config[key] != saved_config.get(key)]
        if differences:
            raise ValueError(f"Resume requires the original settings. Changed: {', '.join(differences)}.")
        if final_model_exists:
            mark_completed(run_dir)
            completed_step = json.loads(completed_path.read_text(encoding="utf-8"))["rollout_step"]
            print(f"Run {run_name} already completed final validation at step {completed_step}.", flush=True)
            return run_dir
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        start_step = checkpoint["step"]
        if not checkpoint.get("completed") and metrics_path.stat().st_size < checkpoint["metrics_bytes"]:
            raise ValueError("metrics.jsonl is shorter than the checkpoint's recorded offset.")
    else:
        if gpu_memory_utilization is None:
            gpu_memory_utilization = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION
        config["vllm_gpu_memory_utilization"] = gpu_memory_utilization
        run_dir.mkdir(parents=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        metrics_path.touch()
    print(
        f"Run {run_name}: outputs={run_dir.resolve()}, questions_per_step={questions_per_step}, "
        f"train_batch_size={train_batch_size} ({num_minibatches}x updates/rollout), "
        f"baseline={args.baseline}, advantage_normalizer={args.advantage_normalizer}, "
        f"importance_reweighting={args.importance_reweighting_method}, cliprange={args.cliprange}, "
        f"loss_normalization={args.loss_normalization}, normalization_constant={normalization_constant}",
        flush=True,
    )

    policy, tokenizer = get_model_and_tokenizer(args.model_id, "cuda:0")
    guide_texts: dict[str, str] | None = None
    guide_ids: dict[str, list[int]] | None = None
    if args.guide_all_wrong or args.sft_all_wrong:
        guide_texts, guide_ids = build_guide_tables(args.train_path, tokenizer, args.max_tokens)
        print(f"Loaded {len(guide_ids)} reference demonstrations.", flush=True)
    if checkpoint is not None:
        policy.load_state_dict(checkpoint.pop("model"))
        if checkpoint.get("completed"):
            save_final_model(run_dir, policy, tokenizer, start_step, checkpoint["validation_metrics"])
            return run_dir
    # 策略的训练前向一次处理完整序列，只在 vLLM 生成时缓存 KV。
    use_cache = policy.config.use_cache
    policy.config.use_cache = False
    pad_token_id = tokenizer.pad_token_id
    if not isinstance(pad_token_id, int):
        raise TypeError("The tokenizer must define an integer pad token ID.")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint.pop("optimizer"))
        # 丢弃断点之后可能已写入、但将重新执行的指标行。
        with metrics_path.open("r+b") as metrics_file:
            metrics_file.truncate(checkpoint["metrics_bytes"])
        print(f"Resuming {run_name} at rollout step {start_step}.", flush=True)
    server = VLLMServer(args.model_id, gpu=1, seed=args.seed, gpu_memory_utilization=gpu_memory_utilization)
    log_name = f"{run_name}-resume-{start_step}" if checkpoint is not None else run_name
    with wandb.init(project=args.wandb_project, name=log_name, group=args.wandb_group, config=config) as run:
        run.define_metric("rollout_step")
        run.define_metric("*", step_metric="rollout_step")
        try:
            server.start()
            server.init_weight_sync("cuda:0")
            print("vLLM ready; initialized NCCL weight sync.", flush=True)
            if checkpoint is not None:
                random.setstate(checkpoint["python_rng"])
                torch.set_rng_state(checkpoint["torch_rng"])
                if checkpoint["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(checkpoint["cuda_rng"], device=next(policy.parameters()).device)
            for step in range(start_step, args.n_steps + 1):
                started = perf_counter()
                server.sync_policy_weights(policy)
                metrics = {"rollout_step": step, "time/sync": perf_counter() - started}
                validation_metrics = {}
                evaluated = False
                resuming_step = checkpoint is not None and step == start_step
                if step % args.eval_every == 0 or step == args.n_steps:
                    if resuming_step and checkpoint is not None and checkpoint["validation_metrics"]:
                        validation_metrics = {key: value for key, value in checkpoint["validation_metrics"].items()
                                              if key != "time/eval"}
                    else:
                        started = perf_counter()
                        validation_metrics = evaluate(server, val_examples, val_prompts, reward_fn, sampling,
                                                      run_dir / f"val_{step}.jsonl", eval_n=args.eval_n)
                        validation_metrics["time/eval"] = perf_counter() - started
                        evaluated = True
                    metrics.update(validation_metrics)
                    print(f"Step {step} validation: reward={metrics['val/reward']:.4f}, "
                          f"format={metrics['val/format_reward']:.4f}, "
                          f"mean_length={metrics['val/mean_response_length']:.1f}", flush=True)
                if step < args.n_steps:
                    if step % checkpoint_every == 0 and not resuming_step:
                        metrics["time/checkpoint"] = save_checkpoint(run_dir, policy, optimizer, step, validation_metrics)
                    elif evaluated:
                        commit_run_outputs(run_dir)

                log_table = {}
                if step < args.n_steps:
                    start = step * questions_per_step
                    examples = train_examples[start : start + questions_per_step]
                    prompts = [template.format(question=question) for question, _ in examples]
                    repeated_examples = [example for example in examples for _ in range(args.group_size)]
                    truths = [truth for _, truth in repeated_examples]
                    started = perf_counter()
                    completions = server.generate_completions(
                        prompts, {**sampling, "n": args.group_size, "seed": args.seed * 100_003 + step}
                    )
                    metrics["time/generation"] = perf_counter() - started
                    prompt_ids = check_prompt_groups(tokenizer, prompts, completions, args.group_size)
                    if step == 0:
                        metrics.update(audit_rollout_tokens(tokenizer, completions))
                    # (a) 先给模型自己生成的回答打分并计算组指标（注入前），避免污染冷启动指标。
                    orig_texts = [item.text for item in completions]
                    orig_ids = [item.token_ids for item in completions]
                    pre_rewards, pre_reward_metrics = compute_rollout_rewards(reward_fn, orig_texts, truths)
                    _, pre_group_metrics = compute_group_normalized_rewards(
                        pre_rewards,
                        args.group_size,
                        baseline=args.baseline,
                        advantage_normalizer=args.advantage_normalizer,
                    )
                    guiding = guide_active(args.guide_all_wrong, args.guide_until_step, step)
                    train_texts, train_ids, injected = prepare_guided_rollouts(
                        orig_texts,
                        orig_ids,
                        repeated_examples,
                        pre_rewards.tolist(),
                        args.group_size,
                        guide_all_wrong=guiding,
                        guide_texts=guide_texts,
                        guide_ids=guide_ids,
                    )
                    # (b) 仅旧版引导会替换回答。辅助 SFT 的示范不进入 GRPO 分组。
                    batch = pack_prompt_and_output_ids(prompt_ids, train_ids, pad_token_id)
                    sft_weight = sft_weight_at_step(args, step)
                    sft_batch = None
                    if sft_weight > 0:
                        assert guide_ids is not None
                        sft_batch = prepare_sft_batch(
                            pre_rewards, args.group_size, prompt_ids, repeated_examples, guide_ids, pad_token_id
                        )

                    log_rollouts = step % args.log_rollouts_every == 0
                    started = perf_counter()
                    _, training_metrics = run_rollout_updates(
                        policy,
                        optimizer,
                        batch,
                        train_texts,
                        truths,
                        reward_fn,
                        group_size=args.group_size,
                        train_batch_size=train_batch_size,
                        grad_accum=args.grad_accum,
                        max_grad_norm=args.max_grad_norm,
                        baseline=args.baseline,
                        advantage_normalizer=args.advantage_normalizer,
                        importance_reweighting_method=args.importance_reweighting_method,
                        cliprange=args.cliprange,
                        loss_normalization=args.loss_normalization,
                        normalization_constant=normalization_constant,
                        shuffle_seed=args.seed * 100_003 + step,
                        sft_batch=sft_batch,
                        sft_weight=sft_weight,
                    )
                    metrics["time/training"] = perf_counter() - started
                    metrics.update(training_metrics)
                    if args.sft_all_wrong:
                        metrics["sft/weight"] = sft_weight
                        metrics["sft/num_demos"] = 0 if sft_batch is None else len(sft_batch["input_ids"])
                        metrics.setdefault("grpo/loss", metrics["loss"])
                        metrics.setdefault("sft/loss", 0.0)
                        metrics["sft/weighted_loss"] = sft_weight * metrics["sft/loss"]
                    if args.guide_all_wrong:
                        metrics["guide/zero_std_group_fraction_after"] = training_metrics["zero_std_group_fraction"]
                    # 用注入前的原始奖励与组指标覆盖 reward_mean、reward_max、zero_std_group_fraction 等。
                    metrics.update(pre_reward_metrics)
                    metrics.update(pre_group_metrics)
                    successes = (pre_rewards.reshape(-1, args.group_size) == 1).cumsum(dim=1) > 0
                    metrics.update({f"train/pass@{k}": value for k, value in
                                    enumerate(successes.float().mean(dim=0).tolist(), start=1)})
                    metrics["train/mean_response_length"] = mean(len(item.token_ids) for item in completions)
                    metrics["train/truncation_fraction"] = mean(item.finish_reason == "length" for item in completions)
                    if args.guide_all_wrong:
                        metrics["guide/active"] = int(guiding)
                        metrics["guide/num_injected"] = len(injected)
                        metrics["guide/fraction_groups"] = len(injected) / questions_per_step
                        metrics["guide/demo_mean_length"] = (
                            mean(len(train_ids[index]) for index in injected) if injected else float("nan")
                        )
                    if log_rollouts:
                        injected_set = set(injected)
                        rows = [
                            {
                                **rollout_row(question, truth, item, reward_fn(item.text, truth)),
                                "token_ids": item.token_ids,
                                "guided": index in injected_set,
                            }
                            for index, ((question, truth), item) in enumerate(
                                zip(repeated_examples, completions, strict=True)
                            )
                        ]
                        write_rows(run_dir / f"rollouts_{step}.jsonl", rows)
                        log_table["train/rollouts"] = wandb.Table(
                            columns=list(ROLLOUT_COLUMNS), data=[[row[key] for key in ROLLOUT_COLUMNS] for row in rows]
                        )
                    extra_parts = []
                    if args.guide_all_wrong:
                        extra_parts.append(f"guided={len(injected)}/{questions_per_step}")
                    if args.sft_all_wrong:
                        extra_parts.append(f"sft={metrics['sft/num_demos']}/{questions_per_step}, λ={sft_weight:.4g}")
                    if math.isfinite(float(metrics["clip_fraction_active"])):
                        extra_parts.append(
                            f"clip_active={metrics['clip_fraction_active']:.4f} "
                            f"(first={metrics['clip_fraction_first']:.4f})"
                        )
                    if math.isfinite(float(metrics["max_abs_log_ratio_first"])):
                        extra_parts.append(f"max_|log_w|_first={metrics['max_abs_log_ratio_first']:.2e}")
                    extra_str = (", " + ", ".join(extra_parts)) if extra_parts else ""
                    print(
                        f"Step {step} training: reward={metrics['reward_mean']:.4f}, "
                        f"loss={metrics['loss']:.6g}{extra_str}, "
                        f"updates={metrics['train/num_optimizer_steps']}/{num_minibatches}, "
                        f"optimizer_step_skipped={metrics['optimizer_step_skipped']}",
                        flush=True,
                    )

                # JSONL 用 null 保存无定义的指标，W&B 跳过这些值。
                record = {key: None if isinstance(val, float) and not math.isfinite(val) else val
                          for key, val in metrics.items()}
                with metrics_path.open("a", encoding="utf-8") as metrics_file:
                    metrics_file.write(json.dumps(record, allow_nan=False) + "\n")
                if step == args.n_steps:
                    policy.config.use_cache = use_cache
                    save_final_model(run_dir, policy, tokenizer, step, validation_metrics)
                run.log({**{key: val for key, val in record.items() if val is not None}, **log_table})
        finally:
            server.stop()

    print(f"Finished {run_name}: final validation at step {args.n_steps}, outputs={run_dir.resolve()}", flush=True)
    return run_dir


if __name__ == "__main__":
    # Modal 镜像挂载源码，直接执行 scripts/grpo.py 时把项目目录加到导入路径。
    sys.path.insert(0, str(ROOT))
    train(make_parser().parse_args())
