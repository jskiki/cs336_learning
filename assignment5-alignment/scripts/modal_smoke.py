"""Smoke-test the Modal GPU environment for assignment 5 (not part of the assignment).

Checks, on one B200:2 container:
  1. both GPUs are visible; torch / flash-attn / vllm import
  2. OLMo-2-0425-1B loads on cuda:0 with flash_attention_2 (weights cached in the HF volume)
  3. a vLLM server on GPU 1 answers greedy completions
  4. NCCL weight sync from cuda:0 into vLLM works and leaves greedy outputs unchanged

Run (outside the sandbox, without the local proxy):
    env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy -u ALL_PROXY -u all_proxy \
        uv run modal run scripts/modal_smoke.py
"""

import modal

from cs336_alignment.modal_utils import GPU, VOLUME_MOUNTS, image

MODEL_ID = "allenai/OLMo-2-0425-1B"

app = modal.App("cs336-a5-smoke")


@app.function(image=image, gpu=GPU, timeout=30 * 60, volumes={**VOLUME_MOUNTS})
def smoke() -> None:
    import json
    import subprocess
    import time

    import torch

    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    # The Modal GPU image supplies these dependencies.
    import flash_attn  # pyright: ignore[reportMissingImports]
    import vllm  # pyright: ignore[reportMissingImports]

    print(f"torch {torch.__version__}, cuda {torch.version.cuda}, devices {torch.cuda.device_count()}")
    print(f"flash_attn {flash_attn.__version__}, vllm {vllm.__version__}")
    assert torch.cuda.device_count() == 2

    from cs336_alignment.checkpoint import get_model_and_tokenizer
    from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
    from cs336_alignment.vllm_utils import VLLMServer

    t0 = time.time()
    policy, tokenizer = get_model_and_tokenizer(MODEL_ID, "cuda:0")
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"HF policy loaded in {time.time() - t0:.1f}s: {n_params / 1e9:.2f}B params, "
          f"attn={policy.config._attn_implementation}")

    with open("data/gsm8k/test.jsonl") as f:
        examples = [json.loads(next(f)) for _ in range(4)]
    template = open("cs336_alignment/prompts/r1_zero.prompt").read()
    prompts = [template.format(question=ex["question"]) for ex in examples]
    params = {"temperature": 0.0, "max_tokens": 256, "n": 1, "seed": 0,
              "stop": ["</answer>"], "include_stop_str_in_output": True}

    t0 = time.time()
    server = VLLMServer(model_id=MODEL_ID, gpu=1, gpu_memory_utilization=0.5)
    server.start()
    print(f"vLLM server up in {time.time() - t0:.1f}s")
    before = server.generate_completions(prompts, params)

    t0 = time.time()
    server.init_weight_sync("cuda:0")
    server.sync_policy_weights(policy)
    print(f"weight sync (init + 1 push) in {time.time() - t0:.1f}s")
    after = server.generate_completions(prompts, params)

    for ex, b, a in zip(examples, before, after):
        gt = ex["answer"].split("####")[-1].strip()
        print("-" * 60)
        print(repr(b.text[:300]))
        print(f"gt={gt} reward={r1_zero_reward_fn(b.text, gt)} finish={b.finish_reason} "
              f"same_after_sync={a.token_ids == b.token_ids}")
    server.stop()
    assert all(a.token_ids == b.token_ids for a, b in zip(after, before)), "sync changed greedy outputs"
    print("SMOKE TEST PASSED")


@app.local_entrypoint()
def main() -> None:
    smoke.remote()
