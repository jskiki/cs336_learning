"""Run main-run throughput benchmarks (and later, training) on a Modal B200.

Benchmark example (each entry of --shapes is d_model x num_layers):

    uv run modal run scripts/train_dclm_main.py --shapes 1536x20 \
        --micro-batches 64,128 --attention triton,sdpa --compile-options 0,1 \
        --output-dir runs/b200-main-bench
"""

import itertools
import json
from pathlib import Path

import modal

GRID_DATA_DIR = Path("/data/dclm-isoflops-v1")
RUNS_DIR = Path("/data/dclm-main-runs")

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
    """Benchmark each config in turn in one container; failures (e.g. OOM) are recorded."""
    import gc
    import traceback

    import torch

    from cs336_scaling.main_training import RunConfig, run_training

    call_id = modal.current_function_call_id()
    out_dir = RUNS_DIR / "benchmark" / call_id
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, raw in enumerate(configs):
        cfg = RunConfig(**raw)
        try:
            report = run_training(GRID_DATA_DIR, cfg, benchmark_warmup_steps=warmup_steps)
        except Exception as error:  # noqa: BLE001 - keep benchmarking the remaining configs
            report = {
                "kind": "benchmark",
                "config": raw,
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


def parse_shapes(shapes: str) -> list[tuple[int, int]]:
    parsed = []
    for item in shapes.split(","):
        width, layers = item.lower().split("x")
        parsed.append((int(width), int(layers)))
    return parsed


@app.local_entrypoint()
def main(
    shapes: str = "1536x20",
    micro_batches: str = "64",
    attention: str = "triton",
    compile_options: str = "0",
    head_dim: int = 128,
    batch_tokens: int = 2**19,
    warmup_steps: int = 3,
    timed_steps: int = 10,
    output_dir: str = "",
):
    if warmup_steps <= 0 or timed_steps <= 0:
        raise ValueError("warmup_steps and timed_steps must be positive")
    configs = []
    for (width, layers), micro, backend, compiled in itertools.product(
        parse_shapes(shapes),
        [int(m) for m in micro_batches.split(",")],
        attention.split(","),
        [bool(int(c)) for c in compile_options.split(",")],
    ):
        configs.append(
            {
                "d_model": width,
                "num_layers": layers,
                "head_dim": head_dim,
                "batch_tokens": batch_tokens,
                "micro_batch": micro,
                "attention_backend": backend,
                "compile_model": compiled,
                "train_steps": warmup_steps + timed_steps,
                "warmup_steps": 1,
                "decay_frac": 0.0,
                "log_every": timed_steps,
            }
        )
    print(f"Benchmarking {len(configs)} configs on one B200", flush=True)
    reports = benchmark.remote(configs, warmup_steps)

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for index, report in enumerate(reports):
            (out / f"{index:02d}.json").write_text(json.dumps(report, indent=2) + "\n")

    header = f"{'shape':>9} {'micro':>5} {'attn':>6} {'compile':>7} {'params(M)':>9} {'tok/s':>9} {'MFU':>6} {'peak GiB':>8}"
    print(header)
    for report in reports:
        cfg = report["config"]
        shape = f"{cfg['d_model']}x{cfg['num_layers']}"
        prefix = f"{shape:>9} {cfg['micro_batch']:>5} {cfg['attention_backend']:>6} {cfg['compile_model']!s:>7}"
        if "error" in report:
            print(f"{prefix}  FAILED {report['error'][:80]}")
            continue
        print(
            f"{prefix} {report['parameters']['total'] / 1e6:>9.1f} "
            f"{report['tokens_per_second']:>9,.0f} {report['mfu']:>6.1%} "
            f"{report['peak_allocated_bytes'] / 2**30:>8.1f}"
        )
