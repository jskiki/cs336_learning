"""Evaluate the three prompting baselines with `modal run scripts/eval_prompting.py`."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import modal

from cs336_alignment.modal_utils import GPU, REMOTE_ROOT, RUN_TIMEOUT_SECONDS, VOLUME_MOUNTS, image, outputs_volume

MODEL_ID = "allenai/OLMo-2-0425-1B"
OUTPUT_ROOT = Path(REMOTE_ROOT) / "outputs"
SINGAPORE_TIME = timezone(timedelta(hours=8))
app = modal.App("cs336-a5-prompting")


def evaluate(output_root: Path, *, project_root: Path = Path(__file__).resolve().parents[1]) -> None:
    from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
    from cs336_alignment.vllm_utils import VLLMServer

    with (project_root / "data/gsm8k/test.jsonl").open(encoding="utf-8") as dataset:
        examples = [json.loads(line) for line in dataset]
    ground_truths = [example["answer"].rsplit("####", 1)[1].strip() for example in examples]

    prompt_dir = project_root / "cs336_alignment/prompts"
    baselines = (
        ("question_only", "question_only.prompt", question_only_reward_fn, False),
        ("r1_zero", "r1_zero.prompt", r1_zero_reward_fn, True),
        ("r1_zero_three_shot", "r1_zero_three_shot_gsm8k.prompt", r1_zero_reward_fn, True),
    )

    timestamp = datetime.now(SINGAPORE_TIME).strftime("%Y%m%d-%H%M%S-%f")
    output_dir = output_root / f"prompting_baselines-{timestamp}"
    output_dir.mkdir(parents=True)
    print(f"Evaluating {len(examples)} questions per prompt. Results: {output_dir}", flush=True)

    server = VLLMServer(model_id=MODEL_ID, gpu=0)
    try:
        server.start()
        for name, template_file, grade, stop_at_answer in baselines:
            print(f"Generating {name} responses", flush=True)
            template = (prompt_dir / template_file).read_text(encoding="utf-8")
            prompts = [template.format(question=example["question"]) for example in examples]
            sampling_params = {"temperature": 1.0, "top_p": 1.0, "max_tokens": 512, "seed": 0, "n": 1}
            if stop_at_answer:
                sampling_params.update(stop=["</answer>"], include_stop_str_in_output=True)

            completions = server.generate_completions(prompts, sampling_params)
            counts: dict[tuple[float, float], int] = {(1, 1): 0, (1, 0): 0, (0, 0): 0}
            with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as output:
                for prompt, completion, ground_truth in zip(prompts, completions, ground_truths, strict=True):
                    rewards = grade(completion.text, ground_truth)
                    counts[rewards["format_reward"], rewards["answer_reward"]] += 1
                    record = {
                        "prompt": prompt,
                        "response": completion.text,
                        "ground_truth": ground_truth,
                        "finish_reason": completion.finish_reason,
                        "response_token_count": len(completion.token_ids),
                        **rewards,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")

            accuracy = counts[1, 1] / len(examples)
            summary = {
                "num_examples": len(examples),
                "counts": {
                    "format_and_answer_correct": counts[1, 1],
                    "format_correct_only": counts[1, 0],
                    "both_incorrect": counts[0, 0],
                },
                "accuracy": accuracy,
            }
            (output_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(
                f"{name}: format and answer correct={counts[1, 1]}, "
                f"format correct only={counts[1, 0]}, both incorrect={counts[0, 0]}, "
                f"accuracy={accuracy:.2%}",
                flush=True,
            )
    finally:
        server.stop()


@app.function(image=image, gpu=GPU.split(":", 1)[0], timeout=RUN_TIMEOUT_SECONDS, volumes={**VOLUME_MOUNTS})
def evaluate_remote() -> None:
    evaluate(OUTPUT_ROOT, project_root=Path(REMOTE_ROOT))
    outputs_volume.commit()


@app.local_entrypoint()
def main() -> None:
    evaluate_remote.remote()


if __name__ == "__main__":
    evaluate(OUTPUT_ROOT)
