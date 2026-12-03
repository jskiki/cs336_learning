"""Fit scaling laws and plot the completed single-GPU DCLM experiments."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

from fit_isoflops import PowerLawFit, fit_power_law_log_space


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-budget", type=int)
    args = parser.parse_args()

    groups = defaultdict(list)
    seen = set()
    dataset = None
    for path in sorted(args.runs_dir.glob("*.json")):
        run = json.loads(path.read_text())
        if run.get("kind") != "isoflops":
            continue
        signature = run["dataset"], run["val_tokens"]
        if dataset is not None and signature != dataset:
            raise ValueError(f"Different train or validation data in {path}")
        dataset = signature
        budget = run["compute_budget"]
        key = budget, run["parameters"]
        if key in seen:
            raise ValueError(f"Repeated model size at budget {budget:g}: {path}")
        seen.add(key)
        groups[budget].append(run)

    if args.holdout_budget is not None and args.holdout_budget <= 0:
        raise ValueError("The holdout budget must be positive")
    fit_budgets = sorted(set(groups) - {args.holdout_budget})
    if len(fit_budgets) < 3:
        raise ValueError("At least three training budgets are needed for the fit")
    budgets = np.asarray(fit_budgets, dtype=float)

    optima = []
    for budget, group in sorted(groups.items()):
        group.sort(key=lambda run: run["parameters"])
        index = min(range(len(group)), key=lambda i: group[i]["final_loss"])
        best = group[index]
        optima.append(
            {
                "compute_budget": budget,
                "width": best["model"]["d_model"],
                "parameters": best["parameters"],
                "train_tokens": best["train_tokens"],
                "final_loss": best["final_loss"],
                "at_boundary": index in (0, len(group) - 1),
            }
        )
    fit_points = [point for point in optima if point["compute_budget"] in fit_budgets]
    metrics = {
        "parameters": "Model parameters",
        "train_tokens": "Training tokens",
        "final_loss": "Validation loss",
    }
    fits = {}
    for metric in metrics:
        values = np.asarray([point[metric] for point in fit_points], dtype=float)
        fits[metric] = (
            PowerLawFit(float(values[0]), 0.0, 1.0, 0.0)
            if np.all(values == values[0])
            else fit_power_law_log_space(budgets, values)
        )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    profiles, *fit_axes = axes.flat
    for budget, group in sorted(groups.items()):
        style = "o--" if budget == args.holdout_budget else "o-"
        profiles.plot(
            [run["parameters"] for run in group],
            [run["final_loss"] for run in group],
            style,
            label=f"{budget:.2g} FLOPs",
        )
    profiles.set(
        xscale="log",
        xlabel="Model parameters",
        ylabel="Validation loss",
        title="IsoFLOPs profiles",
    )
    bottom, top = profiles.get_ylim()
    profiles.set_ylim(top=top + 0.18 * (top - bottom))
    profiles.legend(loc="upper right", ncols=2, fontsize=9)
    plot_budgets = set(groups)
    if args.holdout_budget is not None:
        plot_budgets.add(args.holdout_budget)
    ticks = sorted(plot_budgets)
    tick_labels = [f"{budget / 1e15:g}" for budget in ticks]
    domain = np.geomspace(min(plot_budgets), max(plot_budgets), 100)
    holdout = next(
        (point for point in optima if point["compute_budget"] == args.holdout_budget),
        None,
    )
    for ax, (metric, label) in zip(fit_axes, metrics.items(), strict=True):
        ax.plot(domain, fits[metric].predict(domain), label="Power-law fit")
        ax.scatter(
            budgets, [point[metric] for point in fit_points], label="Best observed"
        )
        if holdout is not None:
            ax.scatter(
                args.holdout_budget, holdout[metric], marker="x", label="Holdout"
            )
        ax.set(xscale="log", xlabel=r"Target FLOPs ($10^{15}$)", ylabel=label)
        ax.set_xticks(ticks, tick_labels)
        ax.xaxis.set_minor_locator(NullLocator())
        if metric != "final_loss":
            ax.set_yscale("log")
        ax.legend()

    summary = {
        "optima": optima,
        "fits": {name: asdict(fit) for name, fit in fits.items()},
        "holdout_budget": args.holdout_budget,
        "holdout_prediction": (
            {
                name: float(fit.predict(args.holdout_budget))
                for name, fit in fits.items()
            }
            if args.holdout_budget is not None
            else None
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "dclm_isoflops.png", dpi=180)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
