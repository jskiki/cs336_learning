"""GSM8K 示范解答格式转换、RL/SFT 数据划分与打分校验。"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
RewardFunction = Callable[[str, str], dict[str, float]]
ExampleWithSolution = tuple[str, str, str]

CALC_RE = re.compile(r"<<[^>]*>>")


def read_dataset_with_solutions(path: Path | str) -> list[ExampleWithSolution]:
    """读取 GSM8K JSONL 文件，返回 ``(question, truth, solution)`` 三元组。

    答案数字的提取方式与 ``scripts/grpo.py:read_dataset`` 完全一致。
    """
    with Path(path).open(encoding="utf-8") as source:
        examples = [json.loads(line) for line in source]
    return [
        (item["question"], item["answer"].rsplit("####", 1)[1].strip(), item["answer"])
        for item in examples
    ]


def format_reference(solution: str) -> str:
    """将 GSM8K 示范解答改写成 ``r1_zero`` 续写字符串。

    ``r1_zero`` 的 prompt 以 ``Assistant: <think>`` 结尾，因此续写以单个空格开头，
    与 three-shot 示例的格式保持一致。
    """
    reasoning, answer = solution.rsplit("####", 1)
    # 去掉计算器标注，并将换行与多余空格合并为单个空格。
    reasoning = " ".join(CALC_RE.sub("", reasoning).split())
    return f" {reasoning} </think> <answer> {answer.strip()} </answer>"


def split_for_sft(examples: Sequence[T], seed: int, n_train: int = 6400) -> list[T]:
    """返回在给定 ``seed`` 下 GRPO 训练不会用到的留出样本。

    ``examples`` 必须是完整、未过滤且保持原始文件顺序的训练集，这样
    ``rng.shuffle`` 才能完全复现 ``scripts/grpo.py`` 的排列。任何过滤
    （例如去掉打分不为 1 的示范答案）都必须在本函数划分之后进行。
    """
    if not 0 <= n_train <= len(examples):
        raise ValueError(f"n_train must be between 0 and {len(examples)}, got {n_train}.")
    shuffled = list(examples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    return shuffled[n_train:]


def filter_valid_references(
    examples: Iterable[ExampleWithSolution],
    reward_fn: RewardFunction | None = None,
) -> tuple[list[ExampleWithSolution], list[dict[str, object]]]:
    """将样本分为 ``reward == 1.0`` 的有效示范答案与失败样例。"""
    if reward_fn is None:
        from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

        reward_fn = r1_zero_reward_fn

    valid: list[ExampleWithSolution] = []
    failures: list[dict[str, object]] = []
    for index, (question, truth, solution) in enumerate(examples):
        reference = format_reference(solution)
        scores = reward_fn(reference, truth)
        if scores["reward"] == 1.0:
            valid.append((question, truth, solution))
        else:
            failures.append(
                {
                    "index": index,
                    "question": question,
                    "truth": truth,
                    "solution": solution,
                    "reference": reference,
                    "scores": scores,
                }
            )
    return valid, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=Path("data/gsm8k/train.jsonl"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-train", type=int, default=6400)
    args = parser.parse_args()

    examples = read_dataset_with_solutions(args.train_path)
    valid, failures = filter_valid_references(examples)
    print(f"Full dataset: {len(examples)} examples, valid={len(valid)}, failed={len(failures)}")
    for item in failures:
        print(
            f"[FAIL] index={item['index']} truth={item['truth']!r} "
            f"scores={item['scores']} reference={item['reference']!r}"
        )

    sft_split = split_for_sft(examples, seed=args.seed, n_train=args.n_train)
    sft_valid, sft_failures = filter_valid_references(sft_split)
    print(
        f"SFT split (seed={args.seed}, n_train={args.n_train}): "
        f"total={len(sft_split)}, valid={len(sft_valid)}, dropped={len(sft_failures)}"
    )


if __name__ == "__main__":
    main()
