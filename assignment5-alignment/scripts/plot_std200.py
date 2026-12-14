import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]); out = Path(sys.argv[2])
paths = {0: root/"outputs/grpo_modal_seed0/metrics.jsonl"}
for s in (1, 2, 3): paths[s] = root/f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl"
COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894", 3: "#f2a600"}
TEXT, GRID = "#333333", "#e6e6e6"
runs = {s: [json.loads(l) for l in open(p)] for s, p in paths.items()}

def series(s, key):
    xs, ys = [], []
    for r in runs[s]:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            xs.append(r["rollout_step"]); ys.append(float(v))
    return np.array(xs), np.array(ys)

def smooth(y, k):
    if k <= 1 or len(y) < k: return y
    pad = np.pad(y, (k//2, k-1-k//2), mode="edge")
    return np.convolve(pad, np.ones(k)/k, mode="valid")

def style(ax, title, ylabel=None):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=8); ax.set_xlabel("rollout step", fontsize=8, color=TEXT)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8, color=TEXT)

def panel(ax, key, title, k=1, pct=False, ylabel=None):
    grid = np.arange(0, 201)
    stack = []
    for s in sorted(runs):
        x, y = series(s, key)
        if len(x) == 0: continue
        y = y*100 if pct else y
        ys = smooth(y, k)
        ax.plot(x, ys, color=COLORS[s], linewidth=1.0, alpha=0.75, label=f"seed {s}")
        stack.append(np.interp(grid, x, ys, left=np.nan, right=np.nan) if len(x) > 1 else None)
    stack = np.array([v for v in stack if v is not None])
    lo, hi, mu = np.nanmin(stack, 0), np.nanmax(stack, 0), np.nanmean(stack, 0)
    ax.fill_between(grid, lo, hi, color="#999999", alpha=0.15, linewidth=0, label="min–max")
    ax.plot(grid, mu, color="#222222", linewidth=2.0, label="mean of seeds")
    style(ax, title, ylabel)

# Figure 1: validation
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
panel(axes[0], "val/reward", "Validation accuracy (answer reward), %", pct=True)
panel(axes[1], "val/format_reward", "Validation format reward, %", pct=True)
panel(axes[2], "val/mean_response_length", "Validation mean response length, tokens")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(out/"grpo_std200_validation.png", dpi=150); plt.close(fig)

# Figure 2: training (per-step metrics smoothed over 5 steps)
spec = [("reward_mean", "Train reward (total), %", True), ("format_reward_mean", "Train format reward, %", True),
        ("loss", "Loss (updated steps only)", False), ("grad_norm", "Gradient norm (pre-clip)", False),
        ("token_entropy", "Token entropy (nats)", False), ("train/mean_response_length", "Train mean response length", False),
        ("zero_std_group_fraction", "Fraction of groups with zero std", False), ("train/pass@8", "Train pass@8", False),
        ("train/truncation_fraction", "Train truncation fraction (hit 512)", False)]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))
for ax, (key, title, pct) in zip(axes.flat, spec):
    panel(ax, key, title, k=5, pct=pct)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=9)
fig.suptitle("GRPO r1_zero, 4 seeds — per-step training metrics (5-step moving average)", fontsize=11, color=TEXT, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.97)); fig.savefig(out/"grpo_std200_training.png", dpi=150); plt.close(fig)
print("ok")
