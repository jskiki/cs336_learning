"""
Single-GPU stand-in for VLLMServer: run vLLM inside the training process.

Same interface as VLLMServer (start / stop / init_weight_sync / sync_policy_weights /
generate_completions), so scripts/grpo.py can use it unchanged. Policy and vLLM share one
GPU: weights are copied in-process with model.load_weights (no NCCL), and with sleep mode
vLLM offloads its weights to CPU and frees the KV cache while the policy trains.

Requires VLLM_ENABLE_V1_MULTIPROCESSING=0 before vLLM is imported, so the engine core and
its worker live in this process and apply_model can reach the model directly.
"""

import gc
import os

import torch

from cs336_alignment.vllm_utils import VLLMCompletion

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


class ColocatedVLLM:
    def __init__(
        self,
        model_id: str,
        gpu: int | None = None,  # ignored: the engine uses the current CUDA device
        seed: int = 0,
        gpu_memory_utilization: float = 0.3,
        enable_sleep_mode: bool = True,
        max_model_len: int = 2048,
        **_ignored,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enable_sleep_mode = enable_sleep_mode
        self.max_model_len = max_model_len
        self.llm = None
        self.asleep = False

    def start(self) -> None:
        if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
            raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 before importing vLLM.")
        from vllm import LLM

        self.llm = LLM(
            model=self.model_id,
            dtype="bfloat16",
            seed=self.seed,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enable_sleep_mode=self.enable_sleep_mode,
            max_model_len=self.max_model_len,
            enable_prefix_caching=True,
        )
        client = type(self.llm.llm_engine.engine_core).__name__
        if client != "InprocClient":
            raise RuntimeError(f"vLLM engine core is not in-process ({client}); weight sync would not work.")

    def stop(self) -> None:
        if self.llm is None:
            return
        self.llm = None
        gc.collect()
        torch.cuda.empty_cache()

    def init_weight_sync(self, policy_device: str):
        return None  # same process, same GPU: nothing to set up

    def _wake(self) -> None:
        if self.asleep:
            # Return the trainer's cached activation blocks first; vLLM allocates
            # through its own pool and cannot reuse PyTorch's cache.
            torch.cuda.empty_cache()
            self.llm.wake_up()
            self.asleep = False

    def _sleep(self) -> None:
        if self.enable_sleep_mode and not self.asleep:
            # Level 1 keeps the current weights (offloaded to CPU), so eval and the
            # training rollout of the same step can both sleep in between.
            self.llm.sleep(level=1)
            self.asleep = True

    @torch.no_grad()
    def sync_policy_weights(self, policy: torch.nn.Module) -> None:
        self._wake()
        weights = [(name, param.detach()) for name, param in policy.named_parameters()]
        self.llm.apply_model(lambda model: model.load_weights(weights))
        self.llm.reset_prefix_cache()

    def generate_completions(
        self,
        prompts: list[str],
        sampling_params: dict,
        batch_size: int | None = None,
    ) -> list[VLLMCompletion]:
        from vllm import SamplingParams

        self._wake()
        params = SamplingParams(
            n=sampling_params["n"],
            temperature=sampling_params["temperature"],
            top_p=sampling_params.get("top_p", 1.0),
            max_tokens=sampling_params["max_tokens"],
            seed=sampling_params["seed"],
            stop=sampling_params.get("stop"),
            include_stop_str_in_output=sampling_params.get("include_stop_str_in_output", False),
        )
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        # Flatten prompt-major, like the server's choice index: group members stay contiguous.
        completions = [
            VLLMCompletion(
                text=choice.text,
                token_ids=list(choice.token_ids),
                finish_reason=choice.finish_reason,
                prompt_token_ids=list(output.prompt_token_ids),
            )
            for output in outputs
            for choice in sorted(output.outputs, key=lambda choice: choice.index)
        ]
        self._sleep()
        return completions
