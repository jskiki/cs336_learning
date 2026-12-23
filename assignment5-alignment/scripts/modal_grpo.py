"""Launch GRPO with `modal run scripts/modal_grpo.py --seeds 0,1,2,3 --run-name standard`."""

import argparse
import math
import subprocess

import modal

from cs336_alignment.modal_utils import (
    MAX_CONTAINERS,
    REMOTE_ROOT,
    VOLUME_MOUNTS,
    app,
    image,
    quote_command,
    wandb_secret,
)


def build_run_commands(args: argparse.Namespace, seeds: list[int]) -> list[list[str]]:
    config = vars(args).copy()
    run_name = config.pop("run_name")
    resume = config.pop("resume")
    for key in ("seed", "seeds", "gpu", "timeout_hours", "max_containers"):
        config.pop(key)
    if len(seeds) > 1 and config["wandb_group"] is None:
        config["wandb_group"] = run_name
    options = []
    for key, value in config.items():
        if value is None or value is False:
            continue
        options.append("--" + key.replace("_", "-"))
        if value is not True:  # store_true flags take no argument
            options.append(str(value))
    commands = []
    for seed in seeds:
        name = f"{run_name}-seed{seed}" if len(seeds) > 1 else run_name
        command = ["python", "-u", "scripts/grpo.py", *options, "--seed", str(seed), "--run-name", name]
        if resume:
            command.append("--resume")
        commands.append(command)
    return commands


@app.cls(image=image, secrets=[wandb_secret], volumes={**VOLUME_MOUNTS})
class GRPOTrainer:
    @modal.method()
    def train(self, command: list[str]) -> None:
        print(quote_command(command), flush=True)
        subprocess.run(command, cwd=REMOTE_ROOT, check=True)


@app.local_entrypoint()
def modal_main(*argv: str) -> None:
    from scripts.grpo import make_parser

    parser = make_parser(require_run_name=True)
    parser.add_argument("--seeds", help="Comma-separated training seeds")
    parser.add_argument("--gpu", type=str.upper, default="L40S", help="Modal GPU type and optional count (default: L40S:2)")
    parser.add_argument("--timeout-hours", type=float, default=3, help="Timeout per seed in hours (default: 3)")
    parser.add_argument("--max-containers", type=int, default=MAX_CONTAINERS,
                        help=f"Maximum number of seeds running in parallel (default: {MAX_CONTAINERS})")
    args = parser.parse_args(list(argv))
    try:
        seeds = [int(seed) for seed in args.seeds.split(",")] if args.seeds is not None else [args.seed]
    except ValueError:
        parser.error("--seeds must be a comma-separated list of integers")
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must not contain duplicate values")
    gpu_type, separator, gpu_count = args.gpu.partition(":")
    if not separator:
        gpu_count = "2"
    if not gpu_type or not gpu_count.isdecimal() or int(gpu_count) < 2:
        parser.error("--gpu must specify a GPU type and a count of at least two")
    gpu = f"{gpu_type}:{gpu_count}"
    timeout_seconds = args.timeout_hours * 3600
    if not math.isfinite(timeout_seconds) or timeout_seconds < 1:
        parser.error("--timeout-hours must specify a finite timeout of at least one second")
    if args.max_containers < 1:
        parser.error("--max-containers must be positive")

    commands = build_run_commands(args, seeds)
    trainer = GRPOTrainer.with_options(gpu=gpu, timeout=int(timeout_seconds), max_containers=args.max_containers)()
    print(f"Submitting {len(commands)} jobs on {gpu}, up to {args.max_containers} in parallel, "
          f"timeout {args.timeout_hours:g} hours.")
    failures = 0
    for command, result in zip(commands, trainer.train.map(commands, return_exceptions=True), strict=True):
        if isinstance(result, BaseException):
            print(f"Failed: {quote_command(command)}\n{result!r}")
            failures += 1
    if failures:
        raise SystemExit(f"{failures} of {len(commands)} training jobs failed.")
