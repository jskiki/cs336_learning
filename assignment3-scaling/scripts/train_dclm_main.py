"""Throughput benchmarks and resumable training for the main run on a Modal B200.

Benchmark (each entry of --shapes is d_model x num_layers; every combination is run):

    uv run modal run scripts/train_dclm_main.py --shapes 1536x20 \
        --micro-batches 16,32 --attention triton,sdpa --compile-options 0,1 \
        --output-dir runs/b200-main-bench

Scaling benchmark (strong scaling at a fixed global batch; --parallel applies to >1 GPU):

    uv run modal run scripts/train_dclm_main.py --gpus 1,2,4 --parallel ddp,zero1,torch_ddp

Training (one shape; resumes automatically from the run's latest checkpoint on the volume):

    uv run modal run --detach scripts/train_dclm_main.py --mode train --run-name lr-6e-4 \
        --shapes 768x12 --lr 6e-4 --train-steps 2000 --lr-warmup-steps 200 --gpus 2 --parallel ddp

Each training call stops itself before Modal's function timeout (--max-hours), saves a checkpoint
and, unless --no-auto-continue is given, spawns a fresh call that resumes from it. Container
preemptions are retried and also resume from the last checkpoint. Checkpoints and reports live
under /data/dclm-main-runs/train/<run-name>/ on the cs336-a3-dclm volume.
"""

import itertools
import json
from pathlib import Path

import modal

DATA_DIRS = {
    # 40B-token DCLM training stream + the fixed validation split (scripts/prepare_dclm_main.py).
    "main": Path("/data/dclm-main-v1"),
}
RUNS_DIR = Path("/data/dclm-main-runs")
TRAIN_TIMEOUT_SECONDS = 24 * 3600

app = modal.App("cs336-a3-dclm-main")
volume = modal.Volume.from_name("cs336-a3-dclm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential")
    .uv_pip_install("numpy")
    .uv_pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu130")
)
if modal.is_local():
    source = Path(__file__).resolve().parents[1] / "cs336_scaling"
    image = (
        image.add_local_file(source / "__init__.py", "/root/cs336_scaling/__init__.py")
        .add_local_file(source / "main_training.py", "/root/cs336_scaling/main_training.py")
        .add_local_dir(
            source / "torch_model",
            "/root/cs336_scaling/torch_model",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
    )


@app.function(
    image=image,
    volumes={"/data": volume},
    gpu="B200",
    cpu=8,
    memory=32768,
    timeout=3600,
    max_containers=1,
)
def benchmark(configs: list[dict], warmup_steps: int) -> list[dict]:
    """Benchmark each config in turn on every GPU of this container; failures (e.g. OOM) are
    recorded. The GPU count is set per call with ``benchmark.with_options(gpu="B200:N")``."""
    import gc
    import traceback

    import torch

    from cs336_scaling.main_training import RunConfig, launch

    gpus = torch.cuda.device_count()
    call_id = modal.current_function_call_id()
    out_dir = RUNS_DIR / "benchmark" / call_id
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, raw in enumerate(configs):
        cfg = RunConfig(**raw)
        try:
            report = launch(DATA_DIRS["main"], cfg, nprocs=gpus, benchmark_warmup_steps=warmup_steps)
        except Exception as error:  # noqa: BLE001 - keep benchmarking the remaining configs
            report = {
                "kind": "benchmark",
                "config": raw,
                "world_size": gpus,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            print(report["error"], flush=True)
        reports.append(report)
        (out_dir / f"{index:02d}.json").write_text(json.dumps(report, indent=2) + "\n")
        volume.commit()
        gc.collect()
        torch.cuda.empty_cache()
    return reports


@app.function(
    image=image,
    volumes={"/data": volume},
    gpu="B200",
    cpu=8,
    # Loading a checkpoint of a ~1B-parameter model (FP32 weights + Adam state) needs ~16 GB of RAM.
    memory=65536,
    timeout=TRAIN_TIMEOUT_SECONDS,
    retries=modal.Retries(max_retries=2, initial_delay=30.0),
)
def train(
    config: dict,
    run_name: str,
    data: str,
    max_hours: float,
    checkpoint_minutes: float,
    auto_continue: bool,
    gpus: int = 1,
) -> dict:
    """Train (or resume) one run on ``gpus`` GPUs until it finishes or this call's time budget
    runs out. Call through ``train_on(gpus)`` so the container gets that many GPUs."""
    import torch

    from cs336_scaling.main_training import RunConfig, launch

    if torch.cuda.device_count() != gpus:
        raise RuntimeError(f"Expected {gpus} GPUs, the container has {torch.cuda.device_count()}")
    run_dir = RUNS_DIR / "train" / run_name
    volume.reload()  # see the checkpoint committed by the previous call
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"config": config, "data": data, "gpus": gpus}, indent=2) + "\n")

    report = launch(
        DATA_DIRS[data],
        RunConfig(**config),
        nprocs=gpus,
        checkpoint_dir=run_dir,
        checkpoint_every_seconds=checkpoint_minutes * 60,
        max_seconds=max_hours * 3600,
        on_checkpoint=lambda _path: volume.commit(),
    )
    report["data"] = data
    report["function_call_id"] = modal.current_function_call_id()
    text = json.dumps(report, indent=2) + "\n"
    (run_dir / f"report_step{report['step']:07d}.json").write_text(text)
    (run_dir / "report.json").write_text(text)
    volume.commit()

    if not report["finished"] and auto_continue:
        call = train_on(gpus).spawn(config, run_name, data, max_hours, checkpoint_minutes, auto_continue, gpus)
        report["continued_as"] = call.object_id
        print(f"Spawned continuation {call.object_id} from step {report['step']}", flush=True)
    return report


def train_on(gpus: int):
    """The train function on a container with ``gpus`` B200s (8 CPU cores per GPU)."""
    return train.with_options(gpu=f"B200:{gpus}", cpu=8 * gpus)


def parse_shapes(shapes: str) -> list[tuple[int, int]]:
    parsed = []
    for item in shapes.split(","):
        width, layers = item.lower().split("x")
        parsed.append((int(width), int(layers)))
    return parsed


def run_benchmarks(
    shapes: str,
    micro_batches: str,
    attention: str,
    compile_options: str,
    head_dim: int,
    batch_tokens: int,
    context_length: int,
    warmup_steps: int,
    timed_steps: int,
    output_dir: str,
    gpus: str,
    parallel: str,
) -> None:
    if warmup_steps <= 0 or timed_steps <= 0:
        raise ValueError("warmup_steps and timed_steps must be positive")
    gpu_counts = [int(g) for g in gpus.split(",")]
    all_reports = []
    for n in gpu_counts:
        configs = []
        modes = parallel.split(",") if n > 1 else ["ddp"]  # the mode is irrelevant on one GPU
        for (width, layers), micro, backend, compiled, mode in itertools.product(
            parse_shapes(shapes),
            [int(m) for m in micro_batches.split(",")],
            attention.split(","),
            [bool(int(c)) for c in compile_options.split(",")],
            modes,
        ):
            configs.append(
                {
                    "d_model": width,
                    "num_layers": layers,
                    "head_dim": head_dim,
                    "batch_tokens": batch_tokens,
                    "context_length": context_length,
                    "micro_batch": micro,
                    "attention_backend": backend,
                    "compile_model": compiled,
                    "parallel": mode,
                    "train_steps": warmup_steps + timed_steps,
                    "warmup_steps": 1,
                    "decay_frac": 0.0,
                    "log_every": timed_steps,
                }
            )
        print(f"Benchmarking {len(configs)} configs on {n} x B200", flush=True)
        reports = benchmark.with_options(gpu=f"B200:{n}", cpu=8 * n).remote(configs, warmup_steps)
        all_reports.extend(reports)

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for index, report in enumerate(all_reports):
            (out / f"{index:02d}.json").write_text(json.dumps(report, indent=2) + "\n")

    # Strong-scaling efficiency against the 1-GPU run of the same shape/micro-batch/attention/compile.
    def key(cfg: dict) -> tuple:
        return (cfg["d_model"], cfg["num_layers"], cfg["micro_batch"], cfg["attention_backend"], cfg["compile_model"], cfg.get("context_length", 512))

    single = {key(r["config"]): r["tokens_per_second"] for r in all_reports if r.get("world_size") == 1 and "error" not in r}
    header = (
        f"{'shape':>9} {'ctx':>5} {'micro':>5} {'attn':>6} {'comp':>5} {'GPUs':>4} {'mode':>9} "
        f"{'tok/s':>10} {'tok/s/GPU':>10} {'MFU':>6} {'scaling':>7} {'peak GiB':>8}"
    )
    print(header)
    for report in all_reports:
        cfg = report["config"]
        shape = f"{cfg['d_model']}x{cfg['num_layers']}"
        prefix = (
            f"{shape:>9} {cfg.get('context_length', 512):>5} {cfg['micro_batch']:>5} {cfg['attention_backend']:>6} "
            f"{cfg['compile_model']!s:>5} {report.get('world_size', '?'):>4} {cfg.get('parallel', 'ddp'):>9}"
        )
        if "error" in report:
            print(f"{prefix}  FAILED {report['error'][:80]}")
            continue
        base = single.get(key(cfg))
        scaling = f"{report['tokens_per_second'] / (base * report['world_size']):.1%}" if base else "-"
        print(
            f"{prefix} {report['tokens_per_second']:>10,.0f} {report['tokens_per_second_per_gpu']:>10,.0f} "
            f"{report['mfu']:>6.1%} {scaling:>7} {report['peak_allocated_bytes'] / 2**30:>8.1f}"
        )


@app.local_entrypoint()
def main(
    mode: str = "benchmark",
    shapes: str = "1536x20",
    micro_batches: str = "32",
    attention: str = "sdpa",
    compile_options: str = "1",
    head_dim: int = 128,
    batch_tokens: int = 2**19,
    context_length: int = 2048,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    output_dir: str = "",
    gpus: str = "1",
    parallel: str = "ddp",
    # Training-only options.
    run_name: str = "",
    data: str = "main",
    train_steps: int = 0,
    lr: float = 6e-4,
    lr_warmup_steps: int = 1000,
    decay_frac: float = 0.2,
    min_lr_frac: float = 0.0,
    weight_decay: float = 0.1,
    eval_every: int = 500,
    log_every: int = 50,
    seed: int = 42,
    max_hours: float = 23.0,
    checkpoint_minutes: float = 30.0,
    no_auto_continue: bool = False,
    no_wait: bool = False,
):
    if mode == "benchmark":
        run_benchmarks(
            shapes, micro_batches, attention, compile_options, head_dim, batch_tokens,
            context_length, warmup_steps, timed_steps, output_dir, gpus, parallel,
        )
        return
    if mode != "train":
        raise ValueError("--mode must be benchmark or train")

    if not run_name or train_steps <= 0:
        raise ValueError("Training needs --run-name and a positive --train-steps")
    if data not in DATA_DIRS:
        raise ValueError(f"--data must be one of {sorted(DATA_DIRS)}")
    if not 0 < max_hours * 3600 < TRAIN_TIMEOUT_SECONDS - 1800:
        raise ValueError("--max-hours must leave at least 30 minutes before the function timeout")
    (width, layers), = parse_shapes(shapes)
    config = {
        "d_model": width,
        "num_layers": layers,
        "head_dim": head_dim,
        "batch_tokens": batch_tokens,
        "context_length": context_length,
        "micro_batch": int(micro_batches),
        "parallel": parallel,
        "attention_backend": attention,
        "compile_model": bool(int(compile_options)),
        "train_steps": train_steps,
        "lr": lr,
        "warmup_steps": lr_warmup_steps,
        "decay_frac": decay_frac,
        "min_lr_frac": min_lr_frac,
        "weight_decay": weight_decay,
        "eval_every": eval_every,
        "log_every": log_every,
        "seed": seed,
    }
    print(f"Training run {run_name!r}: {json.dumps(config)}", flush=True)
    n_gpus = int(gpus)
    args = (config, run_name, data, max_hours, checkpoint_minutes, not no_auto_continue, n_gpus)
    if no_wait:
        # Fire and forget (use with `modal run --detach`): the run keeps going after this command
        # exits; its report appears under /data/dclm-main-runs/train/<run-name>/report.json.
        call = train_on(n_gpus).spawn(*args)
        print(f"Spawned {run_name!r} as {call.object_id}", flush=True)
        return
    report = train_on(n_gpus).remote(*args)
    summary = {k: report.get(k) for k in ("finished", "step", "train_tokens", "train_seconds", "final_val_loss", "continued_as")}
    print(json.dumps(summary, indent=2))
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{run_name}-step{report['step']:07d}.json").write_text(json.dumps(report, indent=2) + "\n")
