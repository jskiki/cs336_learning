"""Submit the DCLM training pilot on Modal and persist its report."""

import json
from pathlib import Path

import modal

DATA_DIR = Path("/data/dclm-pilot")
RUNS_DIR = Path("/data/dclm-pilot-runs")
GRID_DATA_DIR = Path("/data/dclm-isoflops-v1")
LARGE_GRID_DATA_DIR = Path("/data/dclm-isoflops-300m-v1")
GRID_RUNS_DIR = Path("/data/dclm-isoflops-runs")

app = modal.App("cs336-a3-dclm-training-pilot")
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
        .add_local_file(
            source / "pilot_training.py", "/root/cs336_scaling/pilot_training.py"
        )
        .add_local_dir(
            source / "torch_model",
            "/root/cs336_scaling/torch_model",
            ignore=["**/__pycache__/**", "**/*.pyc"],
        )
    )


@app.function(
    image=image,
    volumes={"/data": volume},
    gpu="L40S",
    cpu=4,
    memory=8192,
    timeout=3600,
    max_containers=1,
)
def train_pilot(
    width: int = 256,
    budget: int = 0,
    grid: bool = False,
    large_grid: bool = False,
    benchmark_steps: int = 0,
) -> str:
    from cs336_scaling.pilot_training import run_dclm_pilot

    data_dir = GRID_DATA_DIR if grid else DATA_DIR
    if large_grid:
        data_dir = LARGE_GRID_DATA_DIR
    report = run_dclm_pilot(
        data_dir, width=width, budget=budget, grid=grid, benchmark_steps=benchmark_steps
    )
    call_id = modal.current_function_call_id()
    report_path = (GRID_RUNS_DIR if grid else RUNS_DIR) / f"{call_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(report_path)
    result = json.dumps(report, indent=2) + "\n"
    report_path.write_text(result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(
    widths: str = "",
    budget: int = 0,
    benchmark: bool = False,
    output_dir: str = "",
    large_grid: bool = False,
    b200: bool = False,
    benchmark_steps: int = 0,
):
    if budget < 0 or (benchmark and budget):
        raise ValueError("Use either --benchmark or a positive --budget")
    if benchmark_steps and (not benchmark or benchmark_steps <= 10):
        raise ValueError(
            "--benchmark-steps requires --benchmark and more than 10 steps"
        )
    grid = benchmark or budget > 0
    if large_grid and not grid:
        raise ValueError("--large-grid requires --budget or --benchmark")
    widths_to_run = (
        [int(width) for width in widths.split(",")]
        if widths
        else ([128, 256, 384] if grid else [256])
    )
    if not grid and widths_to_run != [256]:
        raise ValueError("Custom widths require --benchmark or --budget")
    if any(width <= 0 or width % 64 for width in widths_to_run):
        raise ValueError("Widths must be positive multiples of 64")
    local_output = Path(output_dir) if output_dir else None
    if local_output is not None:
        local_output.mkdir(parents=True, exist_ok=True)

    runner = (
        train_pilot.with_options(gpu="B200", timeout=600 if benchmark else None)
        if b200
        else train_pilot
    )
    for width in widths_to_run:
        result = runner.remote(width, budget, grid, large_grid, benchmark_steps)
        report = json.loads(result)
        if local_output is not None:
            filename = Path(report["report_path"]).name
            (local_output / filename).write_text(result)
        print(result, end="", flush=True)
