"""冷启动 SFT 数据准备、划分、损失掩码与训练步骤单元测试。"""

from __future__ import annotations

import importlib.util
import random
from collections.abc import Callable
from pathlib import Path
from typing import overload

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.grpo import get_response_log_probs, tokenize_prompt_and_output
from cs336_alignment.sft_data import (
    format_reference,
    read_dataset_with_solutions,
    split_for_sft,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures"
TRAIN_PATH = ROOT / "data/gsm8k/train.jsonl"
PROMPT_PATH = ROOT / "cs336_alignment/prompts/r1_zero.prompt"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py") + "_script", ROOT / "scripts" / name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_format_reference_natalia():
    solution = (
        "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
        "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
        "#### 72"
    )
    expected = (
        " Natalia sold 48/2 = 24 clips in May. "
        "Natalia sold 48+24 = 72 clips altogether in April and May. </think> <answer> 72 </answer>"
    )
    assert format_reference(solution) == expected


def test_reference_reward_fraction_at_least_99_percent():
    examples = read_dataset_with_solutions(TRAIN_PATH)
    passed = sum(
        r1_zero_reward_fn(format_reference(solution), truth)["reward"] == 1.0
        for _, truth, solution in examples
    )
    assert passed / len(examples) >= 0.99


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_for_sft_disjoint_from_grpo_train(seed: int):
    grpo = _load_script("grpo.py")
    n_train = 6400

    # 直接复刻 scripts/grpo.py 的读取与打乱流程，并恢复全局 random 状态。
    saved_state = random.getstate()
    try:
        grpo_examples = grpo.read_dataset(TRAIN_PATH)
        random.seed(seed)
        random.shuffle(grpo_examples)
    finally:
        random.setstate(saved_state)
    grpo_questions = {question for question, _ in grpo_examples[:n_train]}

    full_examples = read_dataset_with_solutions(TRAIN_PATH)
    sft_examples = split_for_sft(full_examples, seed=seed, n_train=n_train)
    sft_questions = {question for question, _, _ in sft_examples}
    all_questions = {question for question, _, _ in full_examples}

    assert len(full_examples) == 7473
    assert len(grpo_questions) == n_train
    assert len(sft_questions) == len(full_examples) - n_train
    assert grpo_questions.isdisjoint(sft_questions)
    assert grpo_questions | sft_questions == all_questions
    assert len(grpo_questions | sft_questions) == 7473


def test_sft_train_step_matches_full_batch_gradients():
    torch.manual_seed(0)
    # 两个长度不同的 microbatch，关闭 dropout 后对比累加梯度与整批一次计算的梯度。
    mb1 = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]], dtype=torch.long),
        "labels": torch.tensor([[2, 3, 4], [5, 6, 0]], dtype=torch.long),
        "response_mask": torch.tensor([[False, True, True], [False, True, False]]),
    }
    mb2 = {
        "input_ids": torch.tensor([[7, 8, 9, 10, 11], [12, 13, 14, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([[8, 9, 10, 11, 12], [13, 14, 15, 0, 0]], dtype=torch.long),
        "response_mask": torch.tensor(
            [[True, True, True, True, True], [False, True, True, False, False]]
        ),
    }
    full_batch = {
        key: torch.cat([torch.nn.functional.pad(mb1[key], (0, 2), value=False if key == "response_mask" else 0), mb2[key]])
        for key in ("input_ids", "labels", "response_mask")
    }

    # 参考：整批一次性前向反向，记录损失与每个参数的梯度。
    model = AutoModelForCausalLM.from_pretrained(FIXTURES_PATH / "tiny-gpt2")
    model.eval()
    full_log_probs = get_response_log_probs(model, full_batch["input_ids"], full_batch["labels"])["log_probs"]
    full_mask = full_batch["response_mask"].bool()
    total_tokens = int(full_mask.sum().item())
    ref_loss = (-full_log_probs.masked_fill(~full_mask, 0.0)).sum() / total_tokens
    ref_loss.backward()
    ref_grads = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    model.zero_grad(set_to_none=True)

    # 被测函数：使用 sft_train_step 分 microbatch 累加，用一个不更新参数的假 optimizer 截取梯度。
    captured_grads: dict[str, torch.Tensor] = {}

    class CaptureOptimizer(torch.optim.Optimizer):
        def __init__(self, named_params):
            self.named_params = list(named_params)
            super().__init__([param for _, param in self.named_params], {})

        @overload
        def step(self, closure: None = None) -> None: ...

        @overload
        def step(self, closure: Callable[[], float]) -> float: ...

        def step(self, closure: Callable[[], float] | None = None) -> float | None:
            for name, param in self.named_params:
                if param.grad is not None:
                    captured_grads[name] = param.grad.detach().clone()
            return closure() if closure is not None else None

    sft = _load_script("sft.py")
    stats = sft.sft_train_step(model, [mb1, mb2], CaptureOptimizer(model.named_parameters()), max_grad_norm=None)

    assert stats["num_tokens"] == total_tokens
    assert stats["loss"] == pytest.approx(float(ref_loss.item()), rel=1e-6, abs=1e-6)
    assert set(captured_grads.keys()) == set(ref_grads.keys())
    for name, ref_grad in ref_grads.items():
        torch.testing.assert_close(captured_grads[name], ref_grad, rtol=1e-5, atol=1e-5)


def test_get_lr_linear_warmup():
    sft = _load_script("sft.py")
    assert sft.get_lr(0, 1e-5, 3) == pytest.approx(1e-5 / 3)
    assert sft.get_lr(1, 1e-5, 3) == pytest.approx(2e-5 / 3)
    assert sft.get_lr(2, 1e-5, 3) == pytest.approx(1e-5)
    assert sft.get_lr(10, 1e-5, 3) == pytest.approx(1e-5)
    assert sft.get_lr(0, 1e-5, 0) == pytest.approx(1e-5)


def test_response_mask_decodes_to_reference_completion():
    try:
        tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", local_files_only=True)
    except OSError:
        pytest.skip("本地 HF 缓存中未找到 allenai/OLMo-2-0425-1B tokenizer。")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    question, _, solution = read_dataset_with_solutions(TRAIN_PATH)[0]
    prompt = PROMPT_PATH.read_text(encoding="utf-8").format(question=question)
    reference = format_reference(solution)

    batch = tokenize_prompt_and_output([prompt], [reference], tokenizer)
    response_ids = batch["labels"][0][batch["response_mask"][0]]
    decoded = tokenizer.decode(response_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    assert decoded == reference
