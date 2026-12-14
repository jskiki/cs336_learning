"""Colab single-GPU launcher for scripts/grpo.py.

Runs the unchanged training loop from scripts/grpo.py with two substitutions:
  - VLLMServer -> ColocatedVLLM (vLLM in this process, on the same GPU, with sleep mode);
  - flash_attention_2 -> sdpa for the policy if flash-attn is not installed.
All scripts/grpo.py flags work the same way; only the vLLM memory default is lower.
"""

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Fraction of total GPU memory vLLM may use while awake (weights + KV cache).
# 0.3 of a 40 GB A100 is ~12 GB; on 80 GB pass e.g. --vllm-gpu-memory-utilization 0.25.
COLAB_VLLM_GPU_MEMORY_UTILIZATION = 0.3


def patch_attention_if_needed() -> None:
    if importlib.util.find_spec("flash_attn") is not None:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import cs336_alignment.checkpoint as checkpoint

    def get_model_and_tokenizer(model_id_or_dir: str, device: str):
        model = AutoModelForCausalLM.from_pretrained(
            model_id_or_dir, device_map=device, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        return model, AutoTokenizer.from_pretrained(model_id_or_dir)

    checkpoint.get_model_and_tokenizer = get_model_and_tokenizer
    print("flash-attn not installed; policy uses sdpa attention.", flush=True)


def load_grpo_script():
    spec = importlib.util.spec_from_file_location("grpo_script", ROOT / "scripts/grpo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    import cs336_alignment.vllm_utils as vllm_utils
    from cs336_alignment.vllm_colocated import ColocatedVLLM

    # scripts/grpo.py imports VLLMServer and get_model_and_tokenizer inside train(), so
    # replacing the module attributes before train() runs is enough.
    vllm_utils.VLLMServer = ColocatedVLLM
    patch_attention_if_needed()

    grpo = load_grpo_script()
    grpo.DEFAULT_VLLM_GPU_MEMORY_UTILIZATION = COLAB_VLLM_GPU_MEMORY_UTILIZATION
    os.chdir(ROOT)  # default data paths are relative to the project root
    grpo.train(grpo.make_parser(require_run_name=True).parse_args())


if __name__ == "__main__":
    main()
