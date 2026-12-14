"""Colab probe: check that in-process vLLM generates, sleeps/wakes, and follows weight syncs.

Run once before the real training: python scripts/colab_probe.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from grpo_colab import COLAB_VLLM_GPU_MEMORY_UTILIZATION, patch_attention_if_needed  # noqa: E402

MODEL_ID = "allenai/OLMo-2-0425-1B"


def gib(n: int) -> str:
    return f"{n / 2**30:.1f} GiB"


def report(label: str) -> None:
    free, total = torch.cuda.mem_get_info()
    print(f"[mem] {label}: used {gib(total - free)} / {gib(total)}, torch reserved {gib(torch.cuda.memory_reserved())}",
          flush=True)


def main() -> None:
    patch_attention_if_needed()
    import cs336_alignment.checkpoint as checkpoint
    from cs336_alignment.vllm_colocated import ColocatedVLLM

    print(torch.cuda.get_device_name(0), flush=True)
    template = (ROOT / "cs336_alignment/prompts/r1_zero.prompt").read_text(encoding="utf-8")
    with (ROOT / "data/gsm8k/test.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line)["question"] for _, line in zip(range(4), f)]
    prompts = [template.format(question=q) for q in questions]
    greedy = {"n": 1, "temperature": 0.0, "max_tokens": 64, "seed": 0}

    policy, tokenizer = checkpoint.get_model_and_tokenizer(MODEL_ID, "cuda:0")
    report("policy loaded")
    engine = ColocatedVLLM(MODEL_ID, seed=0, gpu_memory_utilization=COLAB_VLLM_GPU_MEMORY_UTILIZATION)
    engine.start()
    report("vLLM started")

    engine.sync_policy_weights(policy)
    base = engine.generate_completions(prompts, greedy)
    report("after generate + sleep")
    assert len(base) == len(prompts) and all(item.token_ids and item.prompt_token_ids for item in base)
    same_prompt = all(item.prompt_token_ids == tokenizer(p)["input_ids"] for p, item in zip(prompts, base, strict=True))
    print(f"1/4 generation OK (prompt tokens match tokenizer: {same_prompt}); sample:", repr(base[0].text[:120]),
          flush=True)

    again = engine.generate_completions(prompts, greedy)
    assert [c.token_ids for c in again] == [c.token_ids for c in base], "sleep/wake changed the outputs"
    print("2/4 sleep/wake round trip keeps the weights", flush=True)

    original = {name: p.detach().clone() for name, p in policy.named_parameters()}
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    engine.sync_policy_weights(policy)
    perturbed = engine.generate_completions(prompts, greedy)
    changed = sum(a.token_ids != b.token_ids for a, b in zip(perturbed, base, strict=True))
    assert changed == len(prompts), f"only {changed}/{len(prompts)} outputs changed after a weight sync"
    print("3/4 weight sync takes effect (perturbed weights change every output)", flush=True)

    with torch.no_grad():
        for name, p in policy.named_parameters():
            p.copy_(original[name])
    engine.sync_policy_weights(policy)
    restored = engine.generate_completions(prompts, greedy)
    assert [c.token_ids for c in restored] == [c.token_ids for c in base], "restoring weights did not restore outputs"
    print("4/4 restoring the weights restores the outputs", flush=True)
    report("end")
    engine.stop()
    print("PROBE PASSED", flush=True)


if __name__ == "__main__":
    main()
