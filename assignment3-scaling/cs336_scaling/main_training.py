"""DCLM training for the main run, on one GPU or data-parallel over N GPUs of one machine.

Differences from ``pilot_training``:
- FP32 master weights and FP32 Adam state, with BF16 autocast for compute, so small late-schedule
  updates are not rounded away.
- Large global batches via gradient accumulation, and global-norm gradient clipping.
- Warmup-stable-decay (WSD) learning-rate schedule.
- No activation recomputation by default, and a background thread that prefetches batches.
- Data parallelism (``RunConfig.parallel``):
    * ``ddp``: Assignment 2's ``OverlapDDP`` (gradient all-reduce overlapped with backward).
    * ``zero1``: ``OverlapDDP`` reducing each gradient to its owner + Assignment 2's
      ``ShardedOptimizer`` (optimizer state sharded across ranks, ZeRO stage 1).
    * ``torch_ddp``: PyTorch's DistributedDataParallel, as a reference.
  The global batch (``batch_tokens``) is the same for any number of GPUs, so a run's result does
  not depend on the GPU count beyond floating-point summation order.
- Resumable checkpoints written by every rank into a versioned step directory.

Use ``run_training`` directly for one process, or ``launch`` to spawn one process per GPU (or per
CPU "device" with the gloo backend, for tests).
"""

from __future__ import annotations

import json
import math
import os
import queue
import shutil
import socket
import threading
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from .torch_model import (
    FusedAdamW,
    TransformerConfig,
    TransformerLM,
    set_attention_backend,
)
from .torch_model.parallel import OverlapDDP, ShardedOptimizer

# Dense BF16 tensor-core peak of one B200, used only to report MFU. Check against the spec sheet.
B200_BF16_PEAK_FLOPS = 2.25e15
PARALLEL_MODES = ("ddp", "zero1", "torch_ddp")


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    d_model: int
    num_layers: int
    train_steps: int
    head_dim: int = 128
    ffn_mult: int = 3
    context_length: int = 2048
    batch_tokens: int = 2**19
    micro_batch: int = 32  # sequences per forward/backward (32 x 2048 = 65,536 tokens)
    lr: float = 6e-4
    warmup_steps: int = 1000
    decay_frac: float = 0.2
    min_lr_frac: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    max_grad_norm: float = 1.0
    scale_residual_init: bool = True
    qk_norm: bool = True
    attention_backend: str = "sdpa"
    compile_model: bool = False
    checkpoint_mode: str = "none"
    parallel: str = "ddp"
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
        if self.parallel not in PARALLEL_MODES:
            raise ValueError(f"parallel must be one of {PARALLEL_MODES}")

    @property
    def grad_accum(self) -> int:
        """Micro-batches per optimizer step, summed over all GPUs."""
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
        qk_norm=cfg.qk_norm,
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


def _param_groups(model: TransformerLM, cfg: RunConfig) -> list[dict]:
    """Decay matrices only; norms and the embedding table are not decayed."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and not name.startswith("token_embeddings"):
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_optimizer(model: TransformerLM, cfg: RunConfig, *, sharded: bool = False):
    kwargs = {"lr": cfg.lr, "betas": (cfg.beta1, cfg.beta2), "state_dtype": torch.float32}
    if sharded:
        return ShardedOptimizer(_param_groups(model, cfg), FusedAdamW, **kwargs)
    return FusedAdamW(_param_groups(model, cfg), **kwargs)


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
    """Read micro-batches from a uint16 token stream on a background thread.

    Micro-batch ``i`` covers tokens ``[i * span, (i + 1) * span]``. This loader yields micro-batches
    ``start, start + stride, start + 2 * stride, ...``; with ``stride`` = world size and ``start`` =
    first index + rank, the ranks together read every micro-batch exactly once.
    """

    def __init__(
        self,
        tokens: np.ndarray | ConcatTokens,
        *,
        micro_batch: int,
        context_length: int,
        start_micro_batch: int,
        allow_repeat: bool,
        pin: bool,
        stride: int = 1,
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
        self.stride = stride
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
                index += self.stride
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


class ConcatTokens:
    """Several uint16 token files read as one stream; supports len() and contiguous slices."""

    def __init__(self, parts: list[np.memmap]) -> None:
        self.parts = parts
        self.starts = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def __getitem__(self, key: slice) -> np.ndarray:
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("ConcatTokens supports contiguous slices only")
        start, stop, _ = key.indices(len(self))
        if stop <= start:
            return np.empty(0, dtype="<u2")
        first = int(np.searchsorted(self.starts, start, side="right")) - 1
        pieces = []
        while start < stop:
            part_start = int(self.starts[first])
            part = self.parts[first]
            end = min(stop, part_start + len(part))
            pieces.append(part[start - part_start : end - part_start])
            start = end
            first += 1
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


def load_split(data_dir: Path, split: str) -> tuple[np.memmap | ConcatTokens, dict]:
    """Open a split as a token stream: one ``{split}.bin``, or the manifest's ``train_shards``."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest["dtype"] != "uint16-le":
        raise ValueError(f"Unexpected DCLM token format: {manifest['dtype']}")
    count = manifest["tokens"][split]
    if split == "train" and "train_shards" in manifest:
        parts = []
        for shard in manifest["train_shards"]:
            path = data_dir / shard["path"]
            if path.stat().st_size != shard["tokens"] * 2:
                raise ValueError(f"{path.name} size does not match the manifest")
            parts.append(np.memmap(path, dtype="<u2", mode="r", shape=(shard["tokens"],)))
        tokens = ConcatTokens(parts)
        if len(tokens) != count:
            raise ValueError("Shard token counts do not add up to the manifest total")
        return tokens, manifest
    path = data_dir / f"{split}.bin"
    if path.stat().st_size != count * 2:
        raise ValueError(f"{path.name} size does not match the manifest")
    return np.memmap(path, dtype="<u2", mode="r", shape=(count,)), manifest


# ---------------------------------------------------------------------------------------------
# Distributed helpers (all are no-ops in a single process)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _barrier() -> None:
    if _distributed():
        dist.barrier()


def _all_reduce(tensor: torch.Tensor, op=None) -> torch.Tensor:
    if _distributed():
        dist.all_reduce(tensor, op=op or dist.ReduceOp.SUM)
    return tensor


def clip_grad_norm_sharded(params, max_norm: float, owner_of, rank: int) -> torch.Tensor:
    """Global-norm clipping when each rank holds the averaged gradient only for the parameters it
    owns (ZeRO-1 with reduce-to-owner). Other ranks' copies are partial and must not be counted:
    each rank sums squares over its own parameters, the sums are all-reduced, and every rank scales
    its own gradients by the same factor."""
    owned = [p.grad for p in params if p.grad is not None and owner_of(p) == rank]
    device = params[0].device
    squares = torch.zeros((), device=device, dtype=torch.float32)
    if owned:
        squares = torch.stack([g.detach().float().pow(2).sum() for g in owned]).sum()
    total = _all_reduce(squares).sqrt()
    coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
    for grad in owned:
        grad.mul_(coef.to(grad.dtype))
    return total


@torch.no_grad()
def evaluate(model, val_inputs, val_targets, micro_batch: int, device_type: str, *, rank: int = 0, world_size: int = 1) -> float:
    """Mean validation cross-entropy; ranks split the sequences and combine their sums."""
    model.eval()
    total = torch.zeros(2, device=val_inputs.device, dtype=torch.float64)  # [loss sum, sequences]
    mine = range(rank, len(val_inputs), world_size)
    indices = torch.tensor(list(mine), device=val_inputs.device, dtype=torch.long)
    for start in range(0, len(indices), micro_batch):
        batch = indices[start : start + micro_batch]
        with torch.autocast(device_type, dtype=torch.bfloat16):
            loss = model(val_inputs[batch], targets=val_targets[batch]).double()
        total[0] += loss * len(batch)
        total[1] += len(batch)
    model.train()
    total = _all_reduce(total)
    loss = (total[0] / total[1]).item()
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite validation loss")
    return loss


# ---------------------------------------------------------------------------------------------
# Checkpoints

# Fields that may differ between the run that wrote a checkpoint and the run resuming from it.
# Everything else (model shape, batch, optimiser and schedule shape, data, seed) must match.
RESUMABLE_CHANGES = frozenset(
    {"train_steps", "decay_frac", "eval_every", "log_every", "compile_model", "attention_backend", "micro_batch", "parallel"}
)
LATEST_POINTER = "latest.json"


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _optimizer_files(cfg: RunConfig, rank: int) -> tuple[str, bool]:
    """(file name, whether this rank writes it). ZeRO-1 state is per rank; otherwise rank 0 writes
    the full state that every rank holds."""
    if cfg.parallel == "zero1":
        return f"optim_rank{rank}.pt", True
    return "optim.pt", rank == 0


def checkpoint_exists(checkpoint_dir: Path) -> bool:
    return (checkpoint_dir / LATEST_POINTER).exists()


def save_checkpoint(
    checkpoint_dir: Path,
    *,
    model,
    optimizer,
    step: int,
    cfg: RunConfig,
    history: list[dict],
    train_seconds: float,
    rank: int = 0,
    world_size: int = 1,
    keep_steps: frozenset[int] = frozenset(),
) -> Path:
    """Write the full training state for ``step`` and point ``latest.json`` at it.

    Extends Assignment 1's save_checkpoint (model, optimizer, iteration) with what a long,
    resumable, multi-process run needs. Every file is written under ``step_XXXXXXX/`` first; only
    after all ranks finish (barrier) does rank 0 atomically update ``latest.json``, so an
    interruption at any point leaves the previous checkpoint intact. Older step directories are
    then removed, except those in ``keep_steps``. The data position is not stored: the loader
    reads consecutively, so the next batch follows from ``step``.
    """
    step_dir = checkpoint_dir / f"step_{step:07d}"
    if rank == 0:
        step_dir.mkdir(parents=True, exist_ok=True)
    _barrier()
    if rank == 0:
        _atomic_torch_save(
            {
                "model": model.state_dict(),
                "step": step,
                "config": asdict(cfg),
                "world_size": world_size,
                "history": history,
                "train_seconds": train_seconds,
                "rng": {
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "numpy": np.random.get_state(),
                },
            },
            step_dir / "model.pt",
        )
    name, writes = _optimizer_files(cfg, rank)
    if writes:
        _atomic_torch_save(optimizer.state_dict(), step_dir / name)
    _barrier()
    if rank == 0:
        pointer = {"step": step, "dir": step_dir.name, "parallel": cfg.parallel, "world_size": world_size}
        _atomic_write_text(checkpoint_dir / LATEST_POINTER, json.dumps(pointer) + "\n")
        for old in checkpoint_dir.glob("step_*"):
            if old != step_dir and old.is_dir() and int(old.name.removeprefix("step_")) not in keep_steps:
                shutil.rmtree(old)
    _barrier()
    return step_dir


def load_checkpoint(
    checkpoint_dir: Path, *, model, optimizer, cfg: RunConfig, rank: int = 0, world_size: int = 1
) -> dict:
    """Restore model, optimizer and RNG state in place and return the checkpoint's metadata."""
    pointer = json.loads((checkpoint_dir / LATEST_POINTER).read_text())
    step_dir = checkpoint_dir / pointer["dir"]
    state = torch.load(step_dir / "model.pt", map_location="cpu", weights_only=False)
    saved_cfg = state["config"]
    saved_cfg.setdefault("parallel", "ddp")
    current = asdict(cfg)
    changed = {k for k in current if saved_cfg.get(k) != current[k]}
    if changed - RESUMABLE_CHANGES:
        raise ValueError(f"Checkpoint config differs in non-resumable fields: {sorted(changed - RESUMABLE_CHANGES)}")
    if state["step"] > cfg.train_steps:
        raise ValueError(f"Checkpoint is at step {state['step']}, beyond train_steps={cfg.train_steps}")
    was_sharded = saved_cfg["parallel"] == "zero1"
    if was_sharded != (cfg.parallel == "zero1"):
        raise ValueError("Cannot switch between sharded (zero1) and replicated optimizer state on resume")
    if was_sharded and state["world_size"] != world_size:
        raise ValueError(f"ZeRO-1 checkpoint was written by {state['world_size']} ranks, resuming with {world_size}")
    model.load_state_dict(state["model"])
    name, _ = _optimizer_files(cfg, rank)
    optimizer.load_state_dict(torch.load(step_dir / name, map_location="cpu", weights_only=False))
    rng = state["rng"]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])
    return {
        "step": state["step"],
        "history": state["history"],
        "train_seconds": state["train_seconds"],
        "changed_fields": sorted(changed),
        "previous_world_size": state["world_size"],
    }


# ---------------------------------------------------------------------------------------------
# Training


def run_training(
    data_dir: Path,
    cfg: RunConfig,
    *,
    device: str = "cuda",
    rank: int = 0,
    world_size: int = 1,
    benchmark_warmup_steps: int = 0,
    peak_flops: float = B200_BF16_PEAK_FLOPS,
    checkpoint_dir: Path | None = None,
    checkpoint_every_seconds: float = 1800.0,
    max_seconds: float | None = None,
    stop_after_step: int | None = None,
    on_checkpoint=None,
) -> dict:
    """Train up to ``cfg.train_steps`` optimizer steps and return a JSON-serialisable report.

    For ``world_size`` > 1 the process group must already be initialised (see ``launch``); each
    rank runs this function with its own ``rank`` and ``device``.

    With ``benchmark_warmup_steps`` > 0, the first steps (compilation, autotuning) are excluded
    from the timed throughput, and validation and checkpointing are skipped.

    With ``checkpoint_dir``, the run resumes from the latest checkpoint there if one exists, saves
    every ``checkpoint_every_seconds``, keeps the checkpoint where the WSD decay starts (for decay
    branches), and saves before returning. ``max_seconds`` (wall time of this call) and
    ``stop_after_step`` end the call early; the report's ``finished`` flag says whether
    ``train_steps`` was reached. ``on_checkpoint(path)`` runs on rank 0 after every save.
    """
    run_start = perf_counter()
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if world_size > 1 and not _distributed():
        raise RuntimeError("world_size > 1 needs an initialised process group (use launch)")
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    set_attention_backend(cfg.attention_backend)  # type: ignore[arg-type]

    benchmark = benchmark_warmup_steps > 0
    if benchmark and checkpoint_dir is not None:
        raise ValueError("Benchmarks do not checkpoint")
    micro_per_step = cfg.grad_accum
    if micro_per_step % world_size:
        raise ValueError(f"{micro_per_step} micro-batches per step do not split over {world_size} ranks")
    accum = micro_per_step // world_size  # micro-batches per rank and step
    distributed = world_size > 1
    sharded = cfg.parallel == "zero1"
    log = rank == 0

    train_tokens, manifest = load_split(data_dir, "train")
    model = build_model(cfg, manifest["vocab_size"], dev)
    optimizer = build_optimizer(model, cfg, sharded=sharded and distributed)
    params = [p for p in model.parameters()]
    counts = parameter_counts(model)
    token_flops = flops_per_token(model, cfg)

    history: list[dict] = []
    start_step = 0
    previous_train_seconds = 0.0
    resumed_from = None
    if checkpoint_dir is not None and checkpoint_exists(checkpoint_dir):
        meta = load_checkpoint(checkpoint_dir, model=model, optimizer=optimizer, cfg=cfg, rank=rank, world_size=world_size)
        start_step = meta["step"]
        history = meta["history"]
        previous_train_seconds = meta["train_seconds"]
        resumed_from = {
            "step": start_step,
            "changed_fields": meta["changed_fields"],
            "previous_world_size": meta["previous_world_size"],
            "world_size": world_size,
        }
        history.append({"step": start_step, "event": "resumed", **resumed_from})
        if log:
            print(json.dumps(history[-1]), flush=True)

    # Wrap for data parallelism after loading weights (the wrappers broadcast rank 0's weights),
    # and compile after wrapping.
    overlap_ddp = torch_ddp = None
    if distributed and cfg.parallel in ("ddp", "zero1"):
        overlap_ddp = OverlapDDP(model, gradient_owner=optimizer.parameter_owner if sharded else None)
        forward = torch.compile(model) if cfg.compile_model else model
    elif distributed and cfg.parallel == "torch_ddp":
        # broadcast_buffers=False: the only buffers are constant RoPE tables, and a per-forward buffer
        # broadcast would deadlock evaluation, where ranks run different numbers of forwards.
        torch_ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[dev.index] if is_cuda else None, broadcast_buffers=False
        )
        forward = torch.compile(torch_ddp) if cfg.compile_model else torch_ddp
    else:
        forward = torch.compile(model) if cfg.compile_model else model

    def no_sync():
        if overlap_ddp is not None:
            return overlap_ddp.no_sync()
        if torch_ddp is not None:
            return torch_ddp.no_sync()
        return nullcontext()

    needed = cfg.train_steps * cfg.batch_tokens + 1
    if needed > len(train_tokens) and not cfg.allow_data_repeat:
        raise ValueError(f"Run needs {needed:,} training tokens; the file has {len(train_tokens):,}")
    loader = BatchPrefetcher(
        train_tokens,
        micro_batch=cfg.micro_batch,
        context_length=cfg.context_length,
        start_micro_batch=start_step * micro_per_step + rank,
        stride=world_size,
        allow_repeat=cfg.allow_data_repeat,
        pin=is_cuda,
    )

    val_inputs = val_targets = None
    if not benchmark:
        val_tokens, _ = load_split(data_dir, "val")
        n_val = (len(val_tokens) - 1) // cfg.context_length
        flat = torch.from_numpy(np.asarray(val_tokens[: n_val * cfg.context_length + 1], dtype=np.int64)).to(dev)
        val_inputs = flat[:-1].view(n_val, cfg.context_length)
        val_targets = flat[1:].view(n_val, cfg.context_length)

    def run_eval() -> float:
        return evaluate(forward, val_inputs, val_targets, cfg.micro_batch, dev.type, rank=rank, world_size=world_size)

    if log:
        print(
            f"{torch.cuda.get_device_name(dev) if is_cuda else device} x{world_size} ({cfg.parallel}): "
            f"d_model {cfg.d_model}, {cfg.num_layers} layers, {counts['total']:,} params "
            f"({counts['non_embedding']:,} non-embedding), steps {start_step}->{cfg.train_steps} x "
            f"{cfg.batch_tokens:,} tokens, {accum} micro-batches per rank and step",
            flush=True,
        )

    if val_inputs is not None and cfg.eval_every and start_step == 0:
        history.append({"step": 0, "val_loss": run_eval()})
        if log:
            print(json.dumps(history[-1]), flush=True)

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(dev)

    keep_steps = frozenset({cfg.decay_start}) if cfg.decay_start < cfg.train_steps else frozenset()

    def checkpoint(step: int) -> None:
        if checkpoint_dir is None:
            return
        sync()
        seconds = previous_train_seconds + perf_counter() - loop_start
        path = save_checkpoint(
            checkpoint_dir, model=model, optimizer=optimizer, step=step, cfg=cfg, history=history,
            train_seconds=seconds, rank=rank, world_size=world_size, keep_steps=keep_steps,
        )
        if log:
            print(json.dumps({"step": step, "event": "checkpoint", "train_seconds": round(seconds, 1)}), flush=True)
            if on_checkpoint is not None:
                on_checkpoint(path)

    loss_sum = torch.zeros((), device=dev)
    window_steps = 0
    timed_start = None
    loop_start = perf_counter()
    window_start = loop_start
    last_checkpoint = loop_start
    step = start_step
    stopped_early = False
    try:
        for step in range(start_step, cfg.train_steps):
            if benchmark and step == benchmark_warmup_steps:
                sync()
                _barrier()
                timed_start = perf_counter()
            lr = wsd_lr(step, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr
            for micro in range(accum):
                # Only the last micro-batch's backward communicates; earlier ones accumulate locally.
                with no_sync() if micro < accum - 1 else nullcontext():
                    inputs, targets = loader.next(dev)
                    with torch.autocast(dev.type, dtype=torch.bfloat16):
                        loss = forward(inputs, targets=targets)
                    (loss / accum).backward()
                loss_sum += loss.detach().float()
            if overlap_ddp is not None:
                overlap_ddp.finish_gradient_synchronization()
            if sharded and distributed:
                grad_norm = clip_grad_norm_sharded(params, cfg.max_grad_norm, optimizer.parameter_owner, rank)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, foreach=is_cuda)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            window_steps += 1

            done = step + 1
            eval_now = val_inputs is not None and cfg.eval_every and (
                done % cfg.eval_every == 0 or done == cfg.train_steps
            )
            if eval_now or done % cfg.log_every == 0 or done == cfg.train_steps:
                train_loss = (_all_reduce(loss_sum.clone()) / (window_steps * micro_per_step)).item()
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
                    record["val_loss"] = run_eval()
                history.append(record)
                if log:
                    print(json.dumps(record), flush=True)
                loss_sum.zero_()
                window_steps = 0
                window_start = perf_counter()

            # Time-based decisions must agree across ranks, so they are taken together.
            now = perf_counter()
            flags = torch.tensor(
                [
                    max_seconds is not None and now - run_start >= max_seconds,
                    checkpoint_dir is not None and now - last_checkpoint >= checkpoint_every_seconds,
                ],
                device=dev if distributed else "cpu",  # no device sync in single-process runs
                dtype=torch.int32,
            )
            if distributed:
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            out_of_time, checkpoint_due = (bool(x) for x in flags.tolist())
            stop_here = stop_after_step is not None and done >= stop_after_step
            if done < cfg.train_steps and (out_of_time or stop_here):
                checkpoint(done)
                step = done
                stopped_early = True
                break
            if checkpoint_dir is not None and (checkpoint_due or done == cfg.decay_start or done == cfg.train_steps):
                checkpoint(done)
                last_checkpoint = perf_counter()
            step = done

        sync()
    finally:
        loader.close()
    finished = not stopped_early
    train_seconds = previous_train_seconds + perf_counter() - loop_start
    report: dict = {
        "kind": "benchmark" if benchmark else "train",
        "config": asdict(cfg),
        "world_size": world_size,
        "parameters": counts,
        "flops_per_token": token_flops,
        "dataset": manifest["source"],
        "device": torch.cuda.get_device_name(dev) if is_cuda else device,
        "torch_version": str(torch.__version__),
        "finished": finished,
        "step": step,
        "resumed_from": resumed_from,
        "train_tokens": step * cfg.batch_tokens,
        "train_seconds": train_seconds,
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
            tokens_per_second_per_gpu=tokens_per_second / world_size,
            mfu=tokens_per_second * token_flops / (peak_flops * world_size),
            peak_flops_assumed=peak_flops,
        )
    if is_cuda:
        peak = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)], device=dev, dtype=torch.float64)
        if distributed:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        report["peak_allocated_bytes"] = int(peak[0].item())
        report["peak_reserved_bytes"] = int(peak[1].item())
    evals = [r for r in history if "val_loss" in r]
    if finished and evals and evals[-1]["step"] == cfg.train_steps:
        report["final_val_loss"] = evals[-1]["val_loss"]
    return report


# ---------------------------------------------------------------------------------------------
# Multi-process launcher


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world_size: int, port: int, device_type: str, data_dir: str, cfg: dict, kwargs: dict, messages) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
        dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device(device))
    else:
        device = "cpu"
        dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        on_checkpoint = (lambda path: messages.put(("checkpoint", str(path)))) if rank == 0 else None
        report = run_training(
            Path(data_dir), RunConfig(**cfg), device=device, rank=rank, world_size=world_size,
            on_checkpoint=on_checkpoint, **kwargs,
        )
        if rank == 0:
            messages.put(("report", report))
    except BaseException as error:
        messages.put(("error", f"rank {rank}: {type(error).__name__}: {error}"))
        raise
    finally:
        dist.destroy_process_group()


def launch(
    data_dir: Path,
    cfg: RunConfig,
    *,
    nprocs: int,
    device_type: str = "cuda",
    on_checkpoint=None,
    **kwargs,
) -> dict:
    """Run ``run_training`` on ``nprocs`` processes (one per GPU, or gloo on CPU) and return rank
    0's report. ``on_checkpoint`` runs in this (parent) process after each checkpoint, e.g. to
    commit a Modal volume. With ``nprocs`` == 1 the training runs in this process."""
    if nprocs == 1:
        return run_training(data_dir, cfg, device=device_type, on_checkpoint=on_checkpoint, **kwargs)
    ctx = torch.multiprocessing.get_context("spawn")
    messages = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(rank, nprocs, port, device_type, str(data_dir), asdict(cfg), kwargs, messages))
        for rank in range(nprocs)
    ]
    for proc in procs:
        proc.start()
    report = None
    errors: list[str] = []
    try:
        while True:
            try:
                kind, payload = messages.get(timeout=2)
            except queue.Empty:
                if all(not p.is_alive() for p in procs):
                    break
                if any(p.exitcode not in (None, 0) for p in procs):
                    # A rank died (e.g. OOM); the others would block in a collective forever.
                    break
                continue
            if kind == "checkpoint" and on_checkpoint is not None:
                on_checkpoint(Path(payload))
            elif kind == "report":
                report = payload
            elif kind == "error":
                errors.append(payload)
    finally:
        for proc in procs:
            proc.join(timeout=60 if report is not None else 5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    failed = [p.exitcode for p in procs if p.exitcode != 0]
    if failed or report is None:
        raise RuntimeError(f"Distributed run failed (exit codes {[p.exitcode for p in procs]}): {errors}")
    return report
