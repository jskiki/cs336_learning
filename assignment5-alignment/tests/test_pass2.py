"""Section 7: leave-one-out pass@2 advantages and pass@k evaluation."""

import importlib.util
import math
from itertools import product
from pathlib import Path

import pytest
import torch

from cs336_alignment.grpo import compute_group_normalized_rewards


def _load_grpo_script():
    spec = importlib.util.spec_from_file_location("grpo_script", Path(__file__).resolve().parents[1] / "scripts/grpo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pass2_weights_match_formula():
    G = 8
    for c in range(G + 1):
        rewards = torch.tensor([1.0] * c + [0.0] * (G - c))
        adv, _ = compute_group_normalized_rewards(rewards, G, baseline="mean", advantage_normalizer="pass2")
        expected = (G - 1 - c) / (G - 1) * (rewards - c / G)
        if c in (0, G):
            expected = torch.zeros(G)
        torch.testing.assert_close(adv, expected)


def test_pass2_expected_gradient_is_proportional_to_pass2_gradient():
    # One question, Bernoulli policy with logit theta: d log pi(o) / d theta = R - eta.
    # True gradient of pass@2 = 1 - (1 - eta)^2 is 2 (1 - eta) * eta (1 - eta).
    G = 8
    ratios = []
    for eta in (0.05, 0.2, 0.5, 0.8, 0.95):
        expected_grad = 0.0
        for outcome in product((0.0, 1.0), repeat=G):
            prob = math.prod(eta if r else 1 - eta for r in outcome)
            rewards = torch.tensor(outcome)
            adv, _ = compute_group_normalized_rewards(rewards, G, baseline="mean", advantage_normalizer="pass2")
            expected_grad += prob * float((adv * (rewards - eta)).sum()) / G
        ratios.append(expected_grad / (2 * (1 - eta) * eta * (1 - eta)))
    for ratio in ratios:
        assert ratio == pytest.approx(ratios[0], rel=1e-6)
    assert ratios[0] == pytest.approx((G - 1) / G * (G - 2) / (G - 1) * 0.5, rel=1e-6)  # 3/8 for G = 8


def test_pass2_rejects_invalid_settings():
    rewards = torch.tensor([1.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        compute_group_normalized_rewards(rewards, 4, baseline="none", advantage_normalizer="pass2")
    with pytest.raises(ValueError):
        compute_group_normalized_rewards(torch.tensor([0.5, 0.0, 1.0, 1.0]), 4, advantage_normalizer="pass2")


def test_pass_at_k_and_evaluate_with_multiple_samples(tmp_path):
    grpo = _load_grpo_script()
    assert grpo.pass_at_k(4, 0, 2) == 0.0
    assert grpo.pass_at_k(4, 1, 1) == pytest.approx(0.25)
    assert grpo.pass_at_k(4, 1, 2) == pytest.approx(0.5)
    assert grpo.pass_at_k(4, 1, 4) == 1.0
    assert grpo.pass_at_k(4, 3, 2) == 1.0

    class Completion:
        def __init__(self, text):
            self.text, self.token_ids, self.finish_reason = text, [1, 2], "stop"

    class FakeServer:
        def generate_completions(self, prompts, params):
            assert params["n"] == 4
            # question 0: 1 of 4 correct; question 1: 4 of 4 correct
            texts = ["right", "wrong", "wrong", "wrong", "right", "right", "right", "right"]
            return [Completion(t) for t in texts]

    def reward_fn(text, truth):
        r = float(text == truth)
        return {"reward": r, "format_reward": 1.0, "answer_reward": r}

    metrics = grpo.evaluate(FakeServer(), [("q0", "right"), ("q1", "right")], ["p0", "p1"], reward_fn,
                            {"temperature": 1.0, "max_tokens": 8}, tmp_path / "val.jsonl", eval_n=4)
    assert metrics["val/reward"] == pytest.approx(5 / 8)
    assert metrics["val/pass@1"] == pytest.approx((0.25 + 1.0) / 2)
    assert metrics["val/pass@2"] == pytest.approx((0.5 + 1.0) / 2)
    assert metrics["val/pass@4"] == pytest.approx(1.0)
    assert len((tmp_path / "val.jsonl").read_text().splitlines()) == 8
