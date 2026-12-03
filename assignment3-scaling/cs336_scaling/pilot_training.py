"""PyTorch training and evaluation for the single-GPU DCLM pilot."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .torch_model import FusedAdamW, TransformerConfig, TransformerLM

BATCH_SIZE = 8
CONTEXT_LENGTH = 512
TOKENS_PER_STEP = BATCH_SIZE * CONTEXT_LENGTH
TRAIN_STEPS = 200
TIMING_WARMUP_STEPS = 10
N_EVALS = 4
PILOT_VAL_STEPS = 8
GRID_VAL_STEPS = 2**18 // TOKENS_PER_STEP
NUM_LAYERS = 4
HEAD_DIM = 64
SEED = 42
LEARNING_RATE = 3e-4
LR_WARMUP_FRAC = 0.05
FINAL_LR_FRAC = 0.1


def map_tokens(path: Path, available_tokens: int, steps: int) -> np.memmap:
    used_tokens = steps * TOKENS_PER_STEP
    if path.stat().st_size != available_tokens * 2:
        raise ValueError(f"{path.name} size does not match the manifest")
    if used_tokens + 1 > available_tokens:
        raise ValueError(
            f"{path.name} needs {used_tokens + 1:,} tokens, but has {available_tokens:,}"
        )

    return np.memmap(path, dtype="<u2", mode="r", shape=(used_tokens + 1,))


def run_dclm_pilot(
    data_dir: Path,
    *,
    width: int = 256,
    budget: int = 0,
    grid: bool = False,
    benchmark_steps: int = 0,
) -> dict:
    """Run the legacy pilot, a throughput check, or a fixed-compute experiment."""
    import triton

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This pilot needs a CUDA GPU with BF16 support")
    if width <= 0 or width % HEAD_DIM:
        raise ValueError(f"Model width must be a positive multiple of {HEAD_DIM}")
    if budget < 0 or (budget and not grid):
        raise ValueError("A compute budget must be positive and use the grid dataset")
    if benchmark_steps < 0 or (benchmark_steps and (budget or not grid)):
        raise ValueError("Custom benchmark steps require a grid benchmark")
    run_start = perf_counter()
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(SEED)

    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["dtype"] != "uint16-le":
        raise ValueError(f"Unexpected DCLM token format: {manifest['dtype']}")
    config = TransformerConfig(
        vocab_size=manifest["vocab_size"],
        context_length=CONTEXT_LENGTH,
        d_model=width,
        d_ff=3 * width,
        num_layers=NUM_LAYERS,
        num_heads=width // HEAD_DIM,
    )
    model = TransformerLM(config, device=device, dtype=torch.bfloat16)
    optimizer = FusedAdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
        state_dtype=torch.float32,
    )
    params = sum(parameter.numel() for parameter in model.parameters())
    if budget:
        train_steps = budget // (6 * params * TOKENS_PER_STEP)
    else:
        train_steps = benchmark_steps or TRAIN_STEPS
    if train_steps <= TIMING_WARMUP_STEPS:
        raise ValueError(f"Budget must cover more than {TIMING_WARMUP_STEPS} steps")
    val_steps = GRID_VAL_STEPS if grid else PILOT_VAL_STEPS
    train_tokens = map_tokens(
        data_dir / "train.bin", manifest["tokens"]["train"], train_steps
    )
    val_tokens = map_tokens(data_dir / "val.bin", manifest["tokens"]["val"], val_steps)
    validation = torch.from_numpy(np.array(val_tokens, dtype=np.int64)).to(device)
    val_shape = (val_steps, BATCH_SIZE, CONTEXT_LENGTH)
    val_inputs = validation[:-1].view(val_shape)
    val_targets = validation[1:].view(val_shape)
    lr_warmup_steps = max(1, round(train_steps * LR_WARMUP_FRAC))
    print(
        f"{torch.cuda.get_device_name()}: width {width}, {params:,} parameters, "
        f"{train_steps} training steps ({train_steps * TOKENS_PER_STEP:,} tokens)",
        flush=True,
    )

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = [
            model(inputs, targets=targets)
            for inputs, targets in zip(val_inputs, val_targets, strict=True)
        ]
        mean_loss = torch.stack(losses).mean().item()
        model.train()
        if not math.isfinite(mean_loss):
            raise RuntimeError("Non-finite validation loss")
        return mean_loss

    start = perf_counter()
    history = [
        {"step": 0, "val_loss": evaluate(), "val_seconds": perf_counter() - start}
    ]
    print(json.dumps(history[-1]), flush=True)
    measured_seconds = 0.0
    previous = 0
    eval_steps = {train_steps * i // N_EVALS for i in range(1, N_EVALS + 1)}
    checkpoints = eval_steps | {TIMING_WARMUP_STEPS}
    if "extension" in manifest:
        checkpoints.update(range(2500, train_steps, 2500))
    for end in sorted(checkpoints):
        torch.cuda.synchronize()
        start = perf_counter()
        losses = []
        for step in range(previous, end):
            if grid:
                if step < lr_warmup_steps:
                    lr_factor = (step + 1) / lr_warmup_steps
                else:
                    progress = (step - lr_warmup_steps + 1) / (
                        train_steps - lr_warmup_steps
                    )
                    lr_factor = (
                        FINAL_LR_FRAC
                        + (1 - FINAL_LR_FRAC) * (1 + math.cos(math.pi * progress)) / 2
                    )
                for group in optimizer.param_groups:
                    group["lr"] = LEARNING_RATE * lr_factor
            offset = step * TOKENS_PER_STEP
            batch = train_tokens[offset : offset + TOKENS_PER_STEP + 1]
            tokens = torch.from_numpy(np.array(batch, dtype=np.int64)).to(device)
            inputs = tokens[:-1].view(BATCH_SIZE, CONTEXT_LENGTH)
            targets = tokens[1:].view(BATCH_SIZE, CONTEXT_LENGTH)
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs, targets=targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        train_loss = torch.stack(losses).mean().item()
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss by step {end}")

        record = {"step": end, "train_loss": train_loss, "train_seconds": seconds}
        if previous >= TIMING_WARMUP_STEPS:
            measured_seconds += seconds
        if end in eval_steps:
            start = perf_counter()
            record["val_loss"] = evaluate()
            record["val_seconds"] = perf_counter() - start
        history.append(record)
        print(json.dumps(record), flush=True)
        previous = end

    return {
        "kind": "isoflops" if budget else "benchmark" if grid else "pilot",
        "compute_budget": budget or None,
        "estimated_flops": 6 * params * train_steps * TOKENS_PER_STEP,
        "final_loss": history[-1]["val_loss"],
        "dataset": manifest["source"],
        **(
            {"dataset_extension": manifest["extension"]}
            if "extension" in manifest
            else {}
        ),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "triton_version": triton.__version__,
        "model": asdict(config),
        "parameters": params,
        "seed": SEED,
        "optimizer": {
            "name": "FusedAdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.01,
            "state_dtype": "float32",
            "schedule": "warmup_cosine" if grid else "constant",
            "warmup_steps": lr_warmup_steps if grid else 0,
            "final_lr_fraction": FINAL_LR_FRAC if grid else 1.0,
        },
        "batch_size": BATCH_SIZE,
        "train_steps": train_steps,
        "train_tokens": train_steps * TOKENS_PER_STEP,
        "val_tokens": val_steps * TOKENS_PER_STEP,
        "run_seconds": perf_counter() - run_start,
        "steady_train_tokens_per_second": (train_steps - TIMING_WARMUP_STEPS)
        * TOKENS_PER_STEP
        / measured_seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "history": history,
    }
