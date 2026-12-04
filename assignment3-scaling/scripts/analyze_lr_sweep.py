"""Analyse the learning-rate / batch-size sweep (roadmap step E) and extrapolate to the main model.

For each proxy width, fit a parabola to final validation loss over log(lr) and take its vertex as
the optimal learning rate. Fit lr*(d) = lr1 * (d / d1)^alpha through the per-width optima and
extrapolate to the target width. The batch-size runs (one width) only measure sensitivity.

    uv run python scripts/analyze_lr_sweep.py REPORT_DIR --target-width 1792 --output-dir Note/lr-sweep
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_reports(report_dir: Path) -> list[dict]:
    reports = []
    for path in sorted(report_dir.glob("*.json")):
        report = json.loads(path.read_text())
        if not report.get("finished") or "final_val_loss" not in report:
            raise ValueError(f"{path.name} is not a finished training report")
        cfg = report["config"]
        reports.append(
            {
                "name": path.stem,
                "d_model": cfg["d_model"],
                "num_layers": cfg["num_layers"],
                "lr": cfg["lr"],
                "batch_tokens": cfg["batch_tokens"],
                "train_tokens": report["train_tokens"],
                "params": report["parameters"]["total"],
                "final_val_loss": report["final_val_loss"],
                "history": [h for h in report["history"] if "val_loss" in h],
            }
        )
    return reports


def parabola_vertex(lrs: list[float], losses: list[float]) -> dict:
    """Vertex of L = a x^2 + b x + c with x = ln(lr); valid only if a > 0 and inside the grid."""
    x = np.log(np.asarray(lrs))
    a, b, c = np.polyfit(x, np.asarray(losses), 2)
    if a <= 0:
        return {"ok": False, "reason": "loss is not convex in log(lr)", "coefficients": [a, b, c]}
    x_star = -b / (2 * a)
    inside = x.min() <= x_star <= x.max()
    return {
        "ok": bool(inside),
        "reason": None if inside else "optimum lies outside the swept range; extend the grid",
        "lr_opt": float(math.exp(x_star)),
        "loss_at_opt": float(a * x_star**2 + b * x_star + c),
        "coefficients": [float(a), float(b), float(c)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("--target-width", type=int, default=1792)
    parser.add_argument("--reference-batch", type=int, default=2**19)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reports = load_reports(args.report_dir)
    lr_runs = [r for r in reports if r["batch_tokens"] == args.reference_batch]
    widths = sorted({r["d_model"] for r in lr_runs})

    summary: dict = {"widths": {}, "batch_sensitivity": []}
    fig, (ax_lr, ax_curve) = plt.subplots(1, 2, figsize=(12, 4.5))
    for width in widths:
        runs = sorted((r for r in lr_runs if r["d_model"] == width), key=lambda r: r["lr"])
        lrs = [r["lr"] for r in runs]
        losses = [r["final_val_loss"] for r in runs]
        fit = parabola_vertex(lrs, losses)
        summary["widths"][width] = {
            "shape": f"{width}x{runs[0]['num_layers']}",
            "params": runs[0]["params"],
            "train_tokens": runs[0]["train_tokens"],
            "runs": [{"lr": r["lr"], "final_val_loss": r["final_val_loss"]} for r in runs],
            "fit": fit,
        }
        line = ax_lr.plot(lrs, losses, "o", label=f"{width}x{runs[0]['num_layers']}")[0]
        a, b, c = fit["coefficients"]
        grid = np.exp(np.linspace(math.log(min(lrs)) - 0.3, math.log(max(lrs)) + 0.3, 100))
        ax_lr.plot(grid, a * np.log(grid) ** 2 + b * np.log(grid) + c, "-", color=line.get_color(), alpha=0.6)
        if fit["ok"]:
            ax_lr.axvline(fit["lr_opt"], color=line.get_color(), ls=":", alpha=0.8)
        for r in runs:
            steps = [h["step"] for h in r["history"]]
            ax_curve.plot(steps, [h["val_loss"] for h in r["history"]], color=line.get_color(),
                          alpha=0.4 + 0.6 * (r["lr"] == lrs[int(np.argmin(losses))]), label=f"{width}, lr {r['lr']:g}")

    optima = {w: s["fit"] for w, s in summary["widths"].items() if s["fit"]["ok"]}
    if len(optima) >= 2:
        ws = np.log(np.asarray(sorted(optima)))
        ls = np.log(np.asarray([optima[w]["lr_opt"] for w in sorted(optima)]))
        alpha, intercept = np.polyfit(ws, ls, 1)
        lr_target = float(math.exp(intercept + alpha * math.log(args.target_width)))
        summary["width_power_law"] = {
            "alpha": float(alpha),
            "lr_at_target": lr_target,
            "target_width": args.target_width,
            "points_used": len(optima),
            "note": "Adam under standard parametrisation typically gives alpha between -1 and -0.5",
        }
    else:
        summary["width_power_law"] = {"error": "need a valid optimum at two or more widths"}

    for r in sorted((r for r in reports if r["batch_tokens"] != args.reference_batch), key=lambda r: r["batch_tokens"]):
        same_width = summary["widths"].get(r["d_model"])
        best_ref = None
        if same_width and same_width["fit"]["ok"]:
            best_ref = same_width["fit"]["loss_at_opt"]
        summary["batch_sensitivity"].append(
            {
                "batch_tokens": r["batch_tokens"],
                "lr": r["lr"],
                "final_val_loss": r["final_val_loss"],
                "reference_batch_best_loss": best_ref,
                "difference": None if best_ref is None else r["final_val_loss"] - best_ref,
            }
        )

    ax_lr.set_xscale("log")
    ax_lr.set_xlabel("peak learning rate")
    ax_lr.set_ylabel("final validation loss")
    ax_lr.set_title("Learning-rate sweep (parabola in log lr)")
    ax_lr.legend()
    ax_curve.set_xlabel("step")
    ax_curve.set_ylabel("validation loss")
    ax_curve.set_title("Validation curves")
    ax_curve.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output_dir / "lr_sweep.png", dpi=150)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
