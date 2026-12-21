"""用 GSM8K 留出题的示范解答对基座模型做少量 SFT 热启动。"""

from __future__ import annotations

import argparse
import json
import random
import sys

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    import torch

PROMPT_DIR = ROOT / "cs336_alignment/prompts"


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--prompt", default="r1_zero", help="prompt 模板名或文件路径")
    parser.add_argument("--train-path", type=Path, default=Path("data/gsm8k/train.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=6400, help="GRPO 使用的训练题数，SFT 使用剩下的留出题")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, required=True, help="模型、分词器与日志的输出目录")
    return parser


def resolve_prompt(name: str) -> Path:
    path = Path(name)
    if path.is_file():
        return path
    if name == "r1_zero_three_shot":
        name = "r1_zero_three_shot_gsm8k"
    return PROMPT_DIR / (name if name.endswith(".prompt") else f"{name}.prompt")

def get_lr(step: int, max_lr: float, warmup_steps: int) -> float:
    """前 ``warmup_steps`` 步线性升到 ``max_lr``，之后保持不变。（线性预热+恒定学习率）"""
    if warmup_steps <= 0 or step >= warmup_steps:
        return max_lr
    return max_lr * (step + 1) / warmup_steps


def sft_train_step(
    policy: torch.nn.Module,
    microbatches: Sequence[dict[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float | None,
) -> dict[str, float | int]:
    """执行一个完整 SFT batch 的前向、反向累加、梯度裁剪与参数更新。

    所有 microbatch 统一除以整个 batch 的续写 token 总数，保证累加后的梯度
    与整批一次性前向反向的结果完全一致。
    """
    import torch

    from cs336_alignment.grpo import get_response_log_probs

    if not microbatches:
        raise ValueError("microbatches 不能为空。")
    total_tokens = int(sum(mb["response_mask"].sum().item() for mb in microbatches))
    if total_tokens <= 0:
        raise ValueError("当前 batch 中没有任何续写 token。")

    device = next(policy.parameters()).device
    batch_loss = 0.0
    try:
        for mb in microbatches:
            input_ids = mb["input_ids"].to(device)
            labels = mb["labels"].to(device)
            response_mask = mb["response_mask"].to(device).bool()
            log_probs = get_response_log_probs(policy, input_ids, labels)["log_probs"]
            # 先把非续写位置置 0，避免极端值下 0 * inf 产生 NaN。
            masked_nll = -log_probs.masked_fill(~response_mask, 0.0)
            loss = masked_nll.sum() / total_tokens
            loss.backward()
            batch_loss += float(loss.detach().item())

        if max_grad_norm is None:
            grads = [param.grad for param in policy.parameters() if param.grad is not None]
            grad_norm = torch.nn.utils.get_total_norm(grads)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)

    return {"loss": batch_loss, "grad_norm": float(grad_norm.item()), "num_tokens": total_tokens}


def train(args: argparse.Namespace) -> Path:
    import torch

    from cs336_alignment.grpo import tokenize_prompt_and_output
    from cs336_alignment.sft_data import (
        filter_valid_references,
        format_reference,
        read_dataset_with_solutions,
        split_for_sft,
    )
    from scripts.grpo_colab import patch_attention_if_needed

    if min(args.epochs, args.batch_size, args.micro_batch_size) <= 0:
        raise ValueError("epochs、batch-size 和 micro-batch-size 必须为正整数。")
    if args.warmup_steps < 0:
        raise ValueError("warmup-steps 不能为负数。")
    if args.lr <= 0:
        raise ValueError("lr 必须为正数。")
    if args.max_grad_norm is not None and args.max_grad_norm <= 0:
        raise ValueError("max-grad-norm 必须为正数。")

    prompt_path = resolve_prompt(args.prompt)
    template = prompt_path.read_text(encoding="utf-8")

    # 严格先按原始顺序划分出 RL 用不到的留出题，再做打分过滤。
    raw_examples = read_dataset_with_solutions(args.train_path)
    sft_split = split_for_sft(raw_examples, seed=args.seed, n_train=args.n_train)
    valid_examples, failed_examples = filter_valid_references(sft_split)
    if not valid_examples:
        raise ValueError("过滤后没有可用的 SFT 样本。")
    pairs = [(template.format(question=q), format_reference(sol)) for q, _, sol in valid_examples]
    print(
        f"SFT 数据准备完成：总训练集 {len(raw_examples)}，留出 {len(sft_split)}，"
        f"通过格式校验 {len(valid_examples)}，过滤 {len(failed_examples)}。",
        flush=True,
    )

    # 未安装 flash-attn 时（例如 Colab），把注意力的实现替换为 sdpa。
    patch_attention_if_needed()
    from cs336_alignment.checkpoint import get_model_and_tokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy, tokenizer = get_model_and_tokenizer(args.model_id, "cuda:0")
    use_cache = policy.config.use_cache
    policy.config.use_cache = False
    if not isinstance(tokenizer.pad_token_id, int):
        raise TypeError("tokenizer 必须定义整数类型的 pad_token_id。")

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    policy.train()
    step = 0
    started = perf_counter()
    for epoch in range(args.epochs):
        epoch_pairs = list(pairs)
        random.Random(args.seed + epoch).shuffle(epoch_pairs)
        for batch_start in range(0, len(epoch_pairs), args.batch_size):
            batch_pairs = epoch_pairs[batch_start : batch_start + args.batch_size]
            microbatches = [
                tokenize_prompt_and_output(
                    [prompt for prompt, _ in mb_pairs],
                    [output for _, output in mb_pairs],
                    tokenizer,
                )
                for mb_start in range(0, len(batch_pairs), args.micro_batch_size)
                if (mb_pairs := batch_pairs[mb_start : mb_start + args.micro_batch_size])
            ]
            current_lr = get_lr(step, args.lr, args.warmup_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            step_stats = sft_train_step(policy, microbatches, optimizer, args.max_grad_norm)
            record = {
                "step": step,
                "epoch": epoch,
                "loss": step_stats["loss"],
                "grad_norm": step_stats["grad_norm"],
                "lr": current_lr,
                "num_tokens": step_stats["num_tokens"],
            }
            with metrics_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, allow_nan=False) + "\n")
            if step == 0 or (step + 1) % 10 == 0 or batch_start + args.batch_size >= len(epoch_pairs):
                print(
                    f"epoch={epoch} step={step} loss={record['loss']:.4f} "
                    f"grad_norm={record['grad_norm']:.4f} lr={current_lr:.2e} "
                    f"num_tokens={record['num_tokens']}",
                    flush=True,
                )
            step += 1

    policy.config.use_cache = use_cache
    policy.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        total_raw_train_examples=len(raw_examples),
        num_held_out_examples=len(sft_split),
        num_sft_examples=len(valid_examples),
        num_dropped_examples=len(failed_examples),
        num_steps=step,
        elapsed_seconds=perf_counter() - started,
    )
    (args.output_dir / "sft_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"SFT 训练完成：共 {step} 步，耗时 {config['elapsed_seconds']:.1f}s，已保存到 {args.output_dir}", flush=True)
    return args.output_dir


if __name__ == "__main__":
    train(make_parser().parse_args())
