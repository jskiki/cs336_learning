"""全错组示范注入与独立辅助 SFT 的单元测试。"""

from __future__ import annotations

import importlib.util
import math
import random
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.grpo import (
    compute_group_normalized_rewards,
    pack_prompt_and_output_ids,
)
from cs336_alignment.sft_data import format_reference, read_dataset_with_solutions

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/gsm8k/train.jsonl"


def _load_grpo_script():
    spec = importlib.util.spec_from_file_location("grpo_script", ROOT / "scripts/grpo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_select_guide_indices_cases():
    grpo = _load_grpo_script()

    # 混合：第 0 组全错选位置 3，第 1 组有一条答对不选。
    assert grpo.select_guide_indices([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], group_size=4) == [3]
    # 全错：每组都选最后一条。
    assert grpo.select_guide_indices([0.0] * 8, group_size=4) == [3, 7]
    # 全对：一条也不选。
    assert grpo.select_guide_indices([1.0] * 8, group_size=4) == []
    # 每组至少一条对（首条或末条）：均不选。
    assert grpo.select_guide_indices([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], group_size=4) == []
    # 长度不能被 group_size 整除时报错。
    with pytest.raises(ValueError):
        grpo.select_guide_indices([0.0, 0.0, 0.0], group_size=4)
    with pytest.raises(ValueError):
        grpo.select_guide_indices([0.0, 0.0], group_size=0)


def test_apply_guidance_replaces_selected_without_mutating_inputs():
    grpo = _load_grpo_script()

    orig_texts = ["a0", "a1", "a2", "a3", "b0", "b1"]
    orig_ids = [[1], [2], [3], [4], [5], [6]]
    texts_snapshot = list(orig_texts)
    ids_snapshot = [list(ids) for ids in orig_ids]

    new_texts, new_ids = grpo.apply_guidance(
        orig_texts,
        orig_ids,
        indices=[2, 5],
        guide_texts=["demo_a", "demo_b"],
        guide_ids=[[10, 11], [20, 21, 22]],
    )

    assert new_texts == ["a0", "a1", "demo_a", "a3", "b0", "demo_b"]
    assert new_ids == [[1], [2], [10, 11], [4], [5], [20, 21, 22]]
    # 原列表内容与元素均未被修改。
    assert orig_texts == texts_snapshot
    assert orig_ids == ids_snapshot


def test_guide_table_decodes_cleanly_and_scores_full_reward():
    grpo = _load_grpo_script()
    try:
        tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B", local_files_only=True)
    except OSError:
        pytest.skip("本地 HF 缓存中未找到 allenai/OLMo-2-0425-1B tokenizer。")

    examples = read_dataset_with_solutions(TRAIN_PATH)
    guide_texts, guide_ids = grpo.build_guide_tables(TRAIN_PATH, tokenizer, max_tokens=512)

    # 随机抽取 100 道题，核对 decode(guide_ids[q]) 与原示范文本一致且拿满分。
    sample = random.Random(0).sample(examples, 100)
    for question, truth, solution in sample:
        expected_text = format_reference(solution)
        assert guide_texts[question] == expected_text
        decoded = tokenizer.decode(
            guide_ids[question], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        assert decoded == expected_text
        assert r1_zero_reward_fn(decoded, truth)["reward"] == 1.0

    # max_tokens 太小时应主动报错而不是悄悄截断。
    with pytest.raises(ValueError, match="max_tokens"):
        grpo.build_guide_tables(TRAIN_PATH, tokenizer, max_tokens=16)


def test_guided_group_advantage_values():
    rewards = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    advantages, _ = compute_group_normalized_rewards(rewards, group_size=8)

    expected_std = math.sqrt(8 * 0.125 * 0.875 / 7)
    expected_pos = (1.0 - 0.125) / (expected_std + 1e-6)
    expected_neg = (0.0 - 0.125) / (expected_std + 1e-6)

    assert advantages[-1].item() == pytest.approx(expected_pos, rel=1e-5)
    assert advantages[-1].item() == pytest.approx(2.47487, rel=1e-3)
    for value in advantages[:-1].tolist():
        assert value == pytest.approx(expected_neg, rel=1e-5)
        assert value == pytest.approx(-0.35355, rel=1e-3)


def test_pre_and_post_guidance_group_metrics():
    # 两道题（G=4）：第 0 组全错，第 1 组全对。
    pre_rewards = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    _, pre_group = compute_group_normalized_rewards(pre_rewards, group_size=4)
    # 注入后第 0 组最后一条变为 1.0，第 1 组不变。
    post_rewards = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    _, post_group = compute_group_normalized_rewards(post_rewards, group_size=4)

    assert pre_group["zero_std_group_fraction"] == pytest.approx(1.0)
    assert post_group["zero_std_group_fraction"] == pytest.approx(0.5)
    # 全部全错时，注入前 reward_max 应为 0.0，不能被注入后的 1.0 覆盖。
    all_wrong = torch.zeros(8)
    _, all_wrong_group = compute_group_normalized_rewards(all_wrong, group_size=4)
    assert all_wrong_group["zero_std_group_fraction"] == pytest.approx(1.0)
    assert all_wrong_group["reward_max"] == pytest.approx(0.0)


def test_guidance_disabled_skips_selection_and_keeps_pack_identical(monkeypatch):
    grpo = _load_grpo_script()

    def _forbid_call(*_args, **_kwargs):
        raise AssertionError("关闭 --guide-all-wrong 时不应调用 select_guide_indices。")

    monkeypatch.setattr(grpo, "select_guide_indices", _forbid_call)

    prompt_ids = [[10, 11]] * 4
    orig_texts = ["wrong0", "wrong1", "wrong2", "wrong3"]
    orig_ids = [[1, 2], [3, 4, 5], [6], [7, 8]]
    repeated_examples = [("q0", "42")] * 4

    train_texts, train_ids, injected = grpo.prepare_guided_rollouts(
        orig_texts,
        orig_ids,
        repeated_examples,
        pre_rewards=[0.0, 0.0, 0.0, 0.0],
        group_size=4,
        guide_all_wrong=False,
    )

    assert injected == []
    assert train_texts == orig_texts
    assert train_ids == orig_ids

    packed_actual = pack_prompt_and_output_ids(prompt_ids, train_ids, pad_token_id=0)
    packed_expected = pack_prompt_and_output_ids(prompt_ids, orig_ids, pad_token_id=0)
    for key in ("input_ids", "labels", "response_mask"):
        torch.testing.assert_close(packed_actual[key], packed_expected[key])


def test_guide_active_respects_until_step():
    grpo = _load_grpo_script()
    # 开关关闭：永远不注入。
    assert not grpo.guide_active(False, None, 0)
    assert not grpo.guide_active(False, 30, 0)
    # 没有上限：一直注入。
    assert grpo.guide_active(True, None, 0)
    assert grpo.guide_active(True, None, 199)
    # 上限 30：第 0–29 步注入，第 30 步起变回普通 GRPO。
    assert grpo.guide_active(True, 30, 0)
    assert grpo.guide_active(True, 30, 29)
    assert not grpo.guide_active(True, 30, 30)
    assert not grpo.guide_active(True, 30, 199)


def test_guide_until_step_requires_guide_all_wrong():
    grpo = _load_grpo_script()
    args = grpo.make_parser().parse_args(["--guide-until-step", "30"])
    assert args.guide_until_step == 30 and not args.guide_all_wrong
    args = grpo.make_parser().parse_args(["--guide-all-wrong", "--guide-until-step", "30"])
    assert args.guide_all_wrong and args.guide_until_step == 30


def test_aux_sft_schedules():
    grpo = _load_grpo_script()
    parser = grpo.make_parser()
    assert grpo.sft_weight_at_step(parser.parse_args([]), 0) == 0
    with pytest.raises(SystemExit):
        parser.parse_args(["--sft-all-wrong", "--guide-all-wrong"])
    args = parser.parse_args(["--sft-all-wrong"])
    assert [grpo.sft_weight_at_step(args, t) for t in (0, 30, 60, 100)] == pytest.approx([0.31, 0.155, 0, 0])
    args = parser.parse_args(["--sft-all-wrong", "--sft-schedule", "cutoff", "--sft-steps", "30"])
    assert [grpo.sft_weight_at_step(args, t) for t in (29, 30)] == [0.31, 0]
    args = parser.parse_args(["--sft-all-wrong", "--sft-schedule", "constant", "--sft-weight", "0.2"])
    assert grpo.sft_weight_at_step(args, 199) == 0.2


@pytest.mark.parametrize("bits,selected,weight", [
    ("0010001100", [0, 2, 4], 0.31),  # 三种组都有，3 条示范分两个微批次
    ("0000000000", [0, 1, 2, 3, 4], 0.31),  # 仅 SFT 有梯度
    ("1011100111", [], 0.31),  # 无全错组
    ("0000000000", [0, 1, 2, 3, 4], 0.0),  # 无更新
    ("0010001100", [0, 2, 4], 0.0),  # 回到标准 GRPO
])
def test_joint_update_matches_single_loss(tiny_train_model, bits, selected, weight):
    """对照整批 loss 一次反传，独立检查掩码、归一化、裁剪、更新次数与熵。"""
    grpo = _load_grpo_script()
    model = tiny_train_model
    reference = deepcopy(model)
    prompts = [[3, i // 2 + 4] for i in range(10)]
    examples = [(str(i // 2), "1") for i in range(10)]
    demos = {str(i): [9] * (i + 1) + [10] for i in range(5)}
    rollout = pack_prompt_and_output_ids(prompts, [[4, 5], [6]] * 5, 0)
    rewards = torch.tensor([float(bit) for bit in bits])
    aux = grpo.prepare_sft_batch(rewards, 2, prompts, examples, demos, 0)
    if selected:
        expected = pack_prompt_and_output_ids([prompts[i * 2] for i in selected], [demos[str(i)] for i in selected], 0)
        assert aux is not None
        for key in expected:
            torch.testing.assert_close(aux[key], expected[key])
    else:
        assert aux is None

    def score(batch):
        logp = reference(input_ids=batch["input_ids"]).logits.log_softmax(-1)
        mask = batch["response_mask"]
        nll = -logp.gather(-1, batch["labels"].unsqueeze(-1)).squeeze(-1)
        return (nll * mask).sum(1) / mask.sum(1), -(logp.exp() * logp).sum(-1)[mask].mean()

    advantages, _ = compute_group_normalized_rewards(rewards, 2)
    nll, entropy = score(rollout)
    rl_loss = (advantages * nll).mean()
    aux_loss = score(aux)[0].sum() / 5 if aux is not None and weight else torch.tensor(0.)
    total = rl_loss + weight * aux_loss
    expected_update = bool(advantages.any()) or bool(selected and weight)
    if expected_update:
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
        torch.optim.SGD(reference.parameters(), lr=0.2).step()

    def reward_fn(response, truth):
        correct = float(response == truth)
        return {"reward": correct, "format_reward": 1.0, "answer_reward": correct}

    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    calls = []
    optimizer.register_step_post_hook(lambda *_: calls.append(1))
    raw, metrics = grpo.run_rollout_updates(
        model, optimizer, rollout, list(bits), ["1"] * 10, reward_fn,
        group_size=2, train_batch_size=10, grad_accum=5, max_grad_norm=0.1,
        baseline="mean", advantage_normalizer="std", importance_reweighting_method="none",
        cliprange=None, loss_normalization="sequence", normalization_constant=None,
        shuffle_seed=0, sft_batch=aux, sft_weight=weight,
    )
    torch.testing.assert_close(raw, rewards)
    assert len(calls) == metrics["train/num_optimizer_steps"] == int(expected_update)
    assert metrics["token_entropy"] == pytest.approx(entropy.item(), abs=1e-6)
    if expected_update:
        assert metrics["loss"] == pytest.approx(total.item(), abs=1e-6)
        assert metrics["grad_norm"] == pytest.approx(norm.item(), abs=1e-5)
    if aux is not None:
        assert metrics["grpo/loss"] == pytest.approx(rl_loss.item(), abs=1e-6)
        assert metrics["sft/loss"] == pytest.approx(aux_loss.item(), abs=1e-6)
    for actual, expected_param in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected_param, atol=1e-6, rtol=1e-5)
        assert actual.grad is None
