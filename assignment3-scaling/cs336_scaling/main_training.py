"""Single-GPU DCLM training for the main run.

Differences from ``pilot_training``:
- FP32 master weights and FP32 Adam state, with BF16 autocast for compute, so small late-schedule
  updates are not rounded away.
- Large global batches via gradient accumulation, and global-norm gradient clipping.
- Warmup-stable-decay (WSD) learning-rate schedule.
- No activation recomputation by default, and a background thread that prefetches batches.
"""

from __future__ import annotations

import json
import math
import queue
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .torch_model import (
    FusedAdamW,
    TransformerConfig,
    TransformerLM,
    set_attention_backend,
)

# Dense BF16 tensor-core peak of one B200, used only to report MFU. Check against the spec sheet.
B200_BF16_PEAK_FLOPS = 2.25e15


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    d_model: int
    num_layers: int
    train_steps: int
    head_dim: int = 128
    ffn_mult: int = 3
    context_length: int = 512
    batch_tokens: int = 2**19
    micro_batch: int = 64
    lr: float = 6e-4
    warmup_steps: int = 1000
    decay_frac: float = 0.2
    min_lr_frac: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    scale_residual_init: bool = True
    attention_backend: str = "triton"
    compile_model: bool = False
    checkpoint_mode: str = "none"
    eval_every: int = 0
    log_every: int = 10
    seed: int = 42
    allow_data_repeat: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.head_dim:
            raise ValueError("d_model must be a multiple of head_dim")
        sequences = self.batch_tokens // self.context_length
        if self.batch_tokens % self.context_length or sequences % self.micro_batch:
            raise ValueError("batch_tokens must be a whole number of micro-batches")
        if not 0 <= self.decay_frac <= 1 or not 0 <= self.min_lr_frac <= 1:
            raise ValueError("decay_frac and min_lr_frac must be in [0, 1]")
        if self.warmup_steps > self.decay_start:
            raise ValueError("Warmup must end before the decay phase starts")

    @property
    def grad_accum(self) -> int:
        return self.batch_tokens // self.context_length // self.micro_batch

    @property
    def decay_start(self) -> int:
        return self.train_steps - round(self.train_steps * self.decay_frac)


def wsd_lr(step: int, cfg: RunConfig) -> float:
    """Learning rate for optimizer update ``step`` (0-indexed)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step < cfg.decay_start:
        return cfg.lr
    progress = (step - cfg.decay_start + 1) / (cfg.train_steps - cfg.decay_start)
    return cfg.lr * (1 - (1 - cfg.min_lr_frac) * progress)


def build_model(cfg: RunConfig, vocab_size: int, device: torch.device) -> TransformerLM:
    config = TransformerConfig(
        vocab_size=vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        d_ff=cfg.ffn_mult * cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.d_model // cfg.head_dim,
    )
    model = TransformerLM(
        config, device=device, dtype=torch.float32, checkpoint_mode=cfg.checkpoint_mode
    )
    if cfg.scale_residual_init:
        # Scale each residual branch's output projection so the residual stream variance
        # does not grow with depth (GPT-2 style 1/sqrt(2L)).
        scale = 1 / math.sqrt(2 * cfg.num_layers)
        with torch.no_grad():
            for layer in model.layers:
                layer.attn.output_proj.weight.mul_(scale)
                layer.ffn.w2.weight.mul_(scale)
    return model


def build_optimizer(model: TransformerLM, cfg: RunConfig) -> FusedAdamW:
    """Decay matrices only; norms and the embedding table are not decayed."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and not name.startswith("token_embeddings"):
            decay.append(param)
        else:
            no_decay.append(param)
    return FusedAdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        state_dtype=torch.float32,
    )


def parameter_counts(model: TransformerLM) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embedding = model.token_embeddings.weight.numel()
    lm_head = model.lm_head.weight.numel()
    return {
        "total": total,
        "embedding": embedding,
        "lm_head": lm_head,
        "non_embedding": total - embedding - lm_head,
    }


def flops_per_token(model: TransformerLM, cfg: RunConfig) -> float:
    """Training FLOPs per token: 6x every matmul weight plus causal attention scores.

    The embedding lookup does no matmul, so the table is excluded. Causal attention does half of
    the full 2 * 2 * T * d forward work per token and layer, giving 6 * L * T * d for training.
    """
    matmul_params = sum(p.numel() for p in model.parameters()) - model.token_embeddings.weight.numel()
    return 6 * matmul_params + 6 * cfg.num_layers * cfg.context_length * cfg.d_model


class BatchPrefetcher:
    """Read consecutive micro-batches from a uint16 token file on a background thread."""

    def __init__(
        self,
        tokens: np.ndarray,
        *,
        micro_batch: int,
        context_length: int,
        start_micro_batch: int,
        allow_repeat: bool,
        pin: bool,
        depth: int = 8,
    ) -> None:
        self.tokens = tokens
        self.micro_batch = micro_batch
        self.context_length = context_length
        self.span = micro_batch * context_length
        self.available = (len(tokens) - 1) // self.span
        if self.available == 0:
            raise ValueError("Token file is smaller than one micro-batch")
        self.allow_repeat = allow_repeat
        self.pin = pin
        self.next_index = start_micro_batch
        self.queue: queue.Queue = queue.Queue(maxsize=depth)
        self.error: Exception | None = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self) -> None:
        try:
            index = self.next_index
            while True:
                if index >= self.available and not self.allow_repeat:
                    raise ValueError(
                        f"Training data exhausted after {self.available:,} micro-batches; "
                        "prepare more tokens or pass allow_data_repeat"
                    )
                offset = (index % self.available) * self.span
                chunk = np.asarray(self.tokens[offset : offset + self.span + 1], dtype=np.int32)
                tensor = torch.from_numpy(chunk)
                if self.pin:
                    tensor = tensor.pin_memory()
                while not self.stopped.is_set():
                    try:
                        self.queue.put(tensor, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if self.stopped.is_set():
                    return
                index += 1
        except Exception as error:  # noqa: BLE001 - surfaced on the training thread
            self.error = error
            self.queue.put(None)

    def close(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=5)

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        tensor = self.queue.get()
        if tensor is None:
            raise RuntimeError("Data loader failed") from self.error
        tokens = tensor.to(device, non_blocking=True).long()
        shape = (self.micro_batch, self.context_length)
        return tokens[:-1].view(shape), tokens[1:].view(shape)


def load_split(data_dir: Path, split: str) -> tuple[np.memmap, dict]:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["dtype"] != "uint16-le":
        raise ValueError(f"Unexpected DCLM token format: {manifest['dtype']}")
    count = manifest["tokens"][split]
    path = data_dir / f"{split}.bin"
    if path.stat().st_size != count * 2:
        raise ValueError(f"{path.name} size does not match the manifest")
    return np.memmap(path, dtype="<u2", mode="r", shape=(count,)), manifest


@torch.no_grad()
def evaluate(model, val_inputs, val_targets, micro_batch: int, device_type: str) -> float:
    model.eval()
    total = torch.zeros((), device=val_inputs.device)
    for start in range(0, len(val_inputs), micro_batch):
        inputs = val_inputs[start : start + micro_batch]
        targets = val_targets[start : start + micro_batch]
        with torch.autocast(device_type, dtype=torch.bfloat16):
            total += model(inputs, targets=targets).float() * len(inputs)
    model.train()
    loss = (total / len(val_inputs)).item()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite validation loss")
    return loss


def run_training(
    data_dir: Path,
    cfg: RunConfig,
    *,
    device: str = "cuda",
    benchmark_warmup_steps: int = 0,
    peak_flops: float = B200_BF16_PEAK_FLOPS,
) -> dict:
    """Train for ``cfg.train_steps`` optimizer steps and return a JSON-serialisable report.

    With ``benchmark_warmup_steps`` > 0, the first steps (compilation, autotuning) are excluded
    from the timed throughput and validation is skipped.
    """
    run_start = perf_counter()
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    set_attention_backend(cfg.attention_backend)  # type: ignore[arg-type]

    train_tokens, manifest = load_split(data_dir, "train")
    model = build_model(cfg, manifest["vocab_size"], dev)
    optimizer = build_optimizer(model, cfg)
    params = [p for p in model.parameters()]
    counts = parameter_counts(model)
    token_flops = flops_per_token(model, cfg)
    forward = torch.compile(model) if cfg.compile_model else model

    needed = cfg.train_steps * cfg.batch_tokens + 1
    if needed > len(train_tokens) and not cfg.allow_data_repeat:
        raise ValueError(f"Run needs {needed:,} training tokens; the file has {len(train_tokens):,}")
    loader = BatchPrefetcher(
        train_tokens,
        micro_batch=cfg.micro_batch,
        context_length=cfg.context_length,
        start_micro_batch=0,
        allow_repeat=cfg.allow_data_repeat,
        pin=is_cuda,
    )

    benchmark = benchmark_warmup_steps > 0
    val_inputs = val_targets = None
    if not benchmark:
        val_tokens, _ = load_split(data_dir, "val")
        n_val = (len(val_tokens) - 1) // cfg.context_length
        flat = torch.from_numpy(np.asarray(val_tokens[: n_val * cfg.context_length + 1], dtype=np.int64)).to(dev)
        val_inputs = flat[:-1].view(n_val, cfg.context_length)
        val_targets = flat[1:].view(n_val, cfg.context_length)

    print(
        f"{torch.cuda.get_device_name() if is_cuda else device}: d_model {cfg.d_model}, "
        f"{cfg.num_layers} layers, {counts['total']:,} params "
        f"({counts['non_embedding']:,} non-embedding), {cfg.train_steps} steps x "
        f"{cfg.batch_tokens:,} tokens, grad accum {cfg.grad_accum}",
        flush=True,
    )

    history: list[dict] = []
    if val_inputs is not None and cfg.eval_every:
        history.append({"step": 0, "val_loss": evaluate(forward, val_inputs, val_targets, cfg.micro_batch, dev.type)})
        print(json.dumps(history[-1]), flush=True)

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize()

    loss_sum = torch.zeros((), device=dev)
    window_steps = 0
    timed_start = None
    window_start = perf_counter()
    try:
        for step in range(cfg.train_steps):
            if benchmark and step == benchmark_warmup_steps:
                sync()
                timed_start = perf_counter()
            lr = wsd_lr(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            for _ in range(cfg.grad_accum):
                inputs, targets = loader.next(dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    loss = forward(inputs, targets=targets)
                (loss / cfg.grad_accum).backward()
                loss_sum += loss.detach().float()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, foreach=is_cuda)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            window_steps += 1

            done = step + 1
            eval_now = val_inputs is not None and cfg.eval_every and (
                done % cfg.eval_every == 0 or done == cfg.train_steps
            )
            if eval_now or done % cfg.log_every == 0 or done == cfg.train_steps:
                train_loss = (loss_sum / (window_steps * cfg.grad_accum)).item()
                seconds = perf_counter() - window_start
                if not math.isfinite(train_loss):
                    raise RuntimeError(f"Non-finite training loss by step {done}")
                record = {
                    "step": done,
                    "lr": lr,
                    "train_loss": train_loss,
                    "grad_norm": grad_norm.item(),
                    "tokens_per_second": window_steps * cfg.batch_tokens / seconds,
                }
                if eval_now:
                    record["val_loss"] = evaluate(forward, val_inputs, val_targets, cfg.micro_batch, dev.type)
                history.append(record)
                print(json.dumps(record), flush=True)
                loss_sum.zero_()
                window_steps = 0
                window_start = perf_counter()

        sync()
    finally:
        loader.close()
    report: dict = {
        "kind": "benchmark" if benchmark else "train",
        "config": asdict(cfg),
        "parameters": counts,
        "flops_per_token": token_flops,
        "dataset": manifest["source"],
        "device": torch.cuda.get_device_name() if is_cuda else device,
        "torch_version": str(torch.__version__),
        "train_tokens": cfg.train_steps * cfg.batch_tokens,
        "run_seconds": perf_counter() - run_start,
        "history": history,
    }
    if timed_start is not None:
        timed_steps = cfg.train_steps - benchmark_warmup_steps
        seconds = perf_counter() - timed_start
        tokens_per_second = timed_steps * cfg.batch_tokens / seconds
        report.update(
            timed_steps=timed_steps,
            step_seconds=seconds / timed_steps,
            tokens_per_second=tokens_per_second,
            mfu=tokens_per_second * token_flops / peak_flops,
            peak_flops_assumed=peak_flops,
        )
    if is_cuda:
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    if history and "val_loss" in history[-1]:
        report["final_val_loss"] = history[-1]["val_loss"]
    return report
