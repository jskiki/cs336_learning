# CS336 Spring 2026 Assignment 5: Alignment

For a full description of the assignment, see the assignment handout at
[cs336_spring2026_assignment5_alignment.pdf](./cs336_spring2026_assignment5_alignment.pdf)

We will include a supplemental (and completely optional) assignment on safety alignment, instruction tuning, and RLHF at [cs336_spring2026_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Setup

As in previous assignments, we use `uv` to manage dependencies.

1. Install all packages except `flash-attn`, then all packages (`flash-attn` is weird)
```
uv sync --no-install-package flash-attn
uv sync
```

2. Run the required unit tests:

``` sh
uv run pytest tests/test_grpo.py
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

## GSM8K 全错组辅助 SFT

在作业目录使用原有 GPU 环境运行。单卡示例使用 `scripts/grpo_colab.py`，双卡可换成 `scripts/grpo.py`。

```sh
python scripts/grpo_colab.py --sft-all-wrong --sft-weight 0.31 --sft-schedule linear --sft-steps 60 \
  --seed 1 --run-name aux-linear60-seed1 --output-dir outputs/coldstart
```

每题保留全部原始回答。只有全错组额外学习一条参考答案。每条示范先对回答 token 的负对数似然取平均，
再把这些均值相加并除以本步总题数（默认 32）。GRPO 与加权 SFT 梯度累积后统一裁剪并更新一次。
使用默认的 mean baseline、sequence 归一化和相同的训练与采样批大小。与旧的 `--guide-all-wrong` 互斥。

- `--sft-schedule linear --sft-steps 60`（默认）从第 0 步的 0.31 线性降到第 60 步的 0。
- `--sft-schedule constant` 全程保持初始权重。
- `--sft-schedule cutoff --sft-steps 30` 仅在第 0–29 步使用初始权重。

对照实验请分别指定不同的 `--run-name`。日志中的 `loss` 为总损失，`grpo/loss` 和 `sft/loss`
为分项，`sft/weighted_loss` 为实际加权项，`sft/weight` 和 `sft/num_demos` 记录当前权重和使用的示范数。
奖励、Pass@k 和熵只统计原始回答。
