"""Prepare and verify a small DCLM token dataset in a Modal CPU container."""

import json
from functools import lru_cache
from pathlib import Path

import modal

DATASET = "mlfoundations/dclm-baseline-1.0-parquet"
REVISION = "817d6752765f6a41261085171dd546b104f60626"
SHARD = (
    "filtered/OH_eli5_vs_rw_v2_bigram_200k_train/"
    "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/"
    "global-shard_01_of_10/local-shard_0_of_10/shard_00000000_processed.parquet"
)
SPLIT_SEED = 67
DOCUMENT_LIMITS = {"train": 1000, "val": 100}
GRID_TOKEN_TARGETS = {"train": 50_000_001, "val": 262_145}
LARGE_GRID_TOKEN_TARGETS = {"train": 300_000_001, "val": GRID_TOKEN_TARGETS["val"]}
END_OF_TEXT = "<|endoftext|>"
VOLUME_ROOT = Path("/data")
OUTPUT_DIR = VOLUME_ROOT / "dclm-pilot"
GRID_OUTPUT_DIR = VOLUME_ROOT / "dclm-isoflops-v1"
LARGE_GRID_OUTPUT_DIR = VOLUME_ROOT / "dclm-isoflops-300m-v1"
TOKENIZER_PATH = Path("/root/owt_bpe_profiled.pkl")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub", "numpy", "pyarrow", "regex"
)
if modal.is_local():
    assignment1 = Path(__file__).resolve().parents[2] / "assignment1-basics"
    image = image.add_local_file(
        assignment1 / "cs336_basics/tokenizer.py", "/root/tokenizer.py"
    ).add_local_file(assignment1 / "data/owt_bpe_profiled.pkl", str(TOKENIZER_PATH))
app = modal.App("cs336-a3-dclm-pilot")
volume = modal.Volume.from_name("cs336-a3-dclm")


def verify_dataset(
    path: Path, source: dict, token_targets: dict[str, int] | None
) -> dict:
    import numpy as np

    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["source"] != source:
        raise ValueError(
            f"Existing dataset at {path} was prepared with a different configuration"
        )

    for split, expected_documents in DOCUMENT_LIMITS.items():
        split_path = path / f"{split}.bin"
        count = manifest["tokens"][split]
        enough_data = (
            count >= token_targets[split]
            if token_targets is not None
            else manifest["documents"][split] == expected_documents and count > 0
        )
        if not enough_data or split_path.stat().st_size != count * 2:
            raise ValueError(f"Unexpected document or token count in {split_path}")
        token_ids = np.memmap(split_path, dtype="<u2", mode="r")
        if (
            int(token_ids.max()) >= manifest["vocab_size"]
            or int(token_ids[-1]) != manifest["eos_token_id"]
        ):
            raise ValueError(f"Invalid token IDs in {split_path}")
    return manifest


@app.function(
    image=image, volumes={str(VOLUME_ROOT): volume}, cpu=2, memory=2048, timeout=1800
)
def prepare_sample(grid: bool = False) -> dict:
    import hashlib
    import random
    from tempfile import TemporaryDirectory

    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from tokenizer import Tokenizer

    source = {
        "dataset": DATASET,
        "revision": REVISION,
        "shard": SHARD,
        "split_seed": SPLIT_SEED,
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),
    }
    output_dir = GRID_OUTPUT_DIR if grid else OUTPUT_DIR
    token_targets = GRID_TOKEN_TARGETS if grid else None
    if token_targets is not None:
        source["token_targets"] = token_targets
    if output_dir.exists():
        return verify_dataset(output_dir, source, token_targets)

    tokenizer = Tokenizer.from_files(
        TOKENIZER_PATH, TOKENIZER_PATH, special_tokens=[END_OF_TEXT]
    )
    vocab_size = max(tokenizer.vocab) + 1
    if vocab_size > 2**16:
        raise ValueError("Tokenizer vocabulary exceeds the uint16 token format")
    (eos_token_id,) = tokenizer.encode(END_OF_TEXT)
    documents = dict.fromkeys(DOCUMENT_LIMITS, 0)
    token_counts = dict.fromkeys(DOCUMENT_LIMITS, 0)
    split_rng = random.Random(SPLIT_SEED)

    def split_ready(split: str) -> bool:
        if token_targets is not None:
            return token_counts[split] >= token_targets[split]
        return documents[split] >= DOCUMENT_LIMITS[split]

    print("Downloading or opening the pinned DCLM shard", flush=True)
    shard_path = hf_hub_download(
        DATASET, SHARD, repo_type="dataset", revision=REVISION, token=False
    )
    parquet = pq.ParquetFile(shard_path)
    next_progress = 5_000_000

    with TemporaryDirectory(prefix=".dclm-pilot-", dir=VOLUME_ROOT) as tmp:
        staging = Path(tmp) / "sample"
        staging.mkdir()
        with (
            (staging / "train.bin").open("wb") as train,
            (staging / "val.bin").open("wb") as val,
        ):
            outputs = {"train": train, "val": val}
            for batch in parquet.iter_batches(batch_size=256, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if not text or not text.strip():
                        continue
                    split = "val" if split_rng.random() < 0.1 else "train"
                    if split_ready(split):
                        continue
                    token_ids = tokenizer.encode(text)
                    token_ids.append(eos_token_id)
                    np.asarray(token_ids, dtype="<u2").tofile(outputs[split])
                    documents[split] += 1
                    token_counts[split] += len(token_ids)
                    if grid and token_counts["train"] >= next_progress:
                        print(
                            f"Tokenized {token_counts['train']:,} training tokens",
                            flush=True,
                        )
                        next_progress += 5_000_000
                    if split_ready("train") and split_ready("val"):
                        break
                if split_ready("train") and split_ready("val"):
                    break

        manifest = {
            "source": source,
            "dtype": "uint16-le",
            "vocab_size": vocab_size,
            "eos_token_id": eos_token_id,
            "documents": documents,
            "tokens": token_counts,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify_dataset(staging, source, token_targets)
        staging.rename(output_dir)

    volume.commit()
    return manifest


@lru_cache(maxsize=1)
def extension_tokenizer():
    from tokenizer import Tokenizer

    tokenizer = Tokenizer.from_files(
        TOKENIZER_PATH, TOKENIZER_PATH, special_tokens=[END_OF_TEXT]
    )
    (eos,) = tokenizer.encode(END_OF_TEXT)
    return tokenizer, eos


def encode_extension_documents(texts: list[str]) -> bytes:
    import numpy as np

    tokenizer, eos = extension_tokenizer()
    tokens = []
    for text in texts:
        tokens.extend(tokenizer.encode(text))
        tokens.append(eos)
    return np.asarray(tokens, dtype="<u2").tobytes()


@app.function(
    image=image, volumes={str(VOLUME_ROOT): volume}, cpu=8, memory=8192, timeout=3600
)
def prepare_large_grid() -> dict:
    import hashlib
    import random
    import shutil
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from tempfile import TemporaryDirectory

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    source = {
        "dataset": DATASET,
        "revision": REVISION,
        "shard": SHARD,
        "split_seed": SPLIT_SEED,
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),
        "token_targets": GRID_TOKEN_TARGETS,
    }
    base = verify_dataset(GRID_OUTPUT_DIR, source, GRID_TOKEN_TARGETS)
    base_train = GRID_OUTPUT_DIR / "train.bin"
    base_val = GRID_OUTPUT_DIR / "val.bin"
    base_bytes = base_train.stat().st_size

    def verify_extension(path: Path) -> dict:
        manifest = verify_dataset(path, source, LARGE_GRID_TOKEN_TARGETS)
        with base_val.open("rb") as original, (path / "val.bin").open("rb") as extended:
            if original.read() != extended.read():
                raise ValueError(
                    "The extended validation data differs from the base split"
                )
        with (
            base_train.open("rb") as original,
            (path / "train.bin").open("rb") as extended,
        ):
            for chunk in iter(lambda: original.read(1 << 20), b""):
                if chunk != extended.read(len(chunk)):
                    raise ValueError(
                        "The extended training stream differs at its prefix"
                    )
        if manifest["extension"]["base_train_tokens"] * 2 != base_bytes:
            raise ValueError("The extension manifest has a different training prefix")
        return manifest

    if LARGE_GRID_OUTPUT_DIR.exists():
        return verify_extension(LARGE_GRID_OUTPUT_DIR)

    shard_dir = SHARD.rsplit("/", 1)[0]
    sibling_shards = sorted(
        path
        for path in HfApi().list_repo_files(
            DATASET, repo_type="dataset", revision=REVISION, token=False
        )
        if path.startswith(f"{shard_dir}/")
        and path.endswith(".parquet")
        and path != SHARD
    )
    shards = [SHARD, *sibling_shards]
    processed_shards = []
    split_rng = random.Random(SPLIT_SEED)
    remaining_base_documents = base["documents"]["train"]
    documents = dict(base["documents"])
    token_counts = dict(base["tokens"])
    target = LARGE_GRID_TOKEN_TARGETS["train"]
    next_progress = 75_000_000

    with TemporaryDirectory(prefix=".dclm-large-grid-", dir=VOLUME_ROOT) as tmp:
        staging = Path(tmp) / "data"
        staging.mkdir()
        shutil.copyfile(base_train, staging / "train.bin")
        shutil.copyfile(base_val, staging / "val.bin")

        with (
            (staging / "train.bin").open("ab") as train,
            ProcessPoolExecutor(max_workers=8, mp_context=get_context("fork")) as pool,
        ):
            for shard in shards:
                print(f"Reading DCLM shard {shard}", flush=True)
                shard_path = hf_hub_download(
                    DATASET, shard, repo_type="dataset", revision=REVISION, token=False
                )
                processed_shards.append(shard)
                parquet = pq.ParquetFile(shard_path)
                for batch in parquet.iter_batches(batch_size=512, columns=["text"]):
                    texts = []
                    for text in batch.column(0).to_pylist():
                        if not text or not text.strip() or split_rng.random() < 0.1:
                            continue
                        if remaining_base_documents:
                            remaining_base_documents -= 1
                            continue
                        texts.append(text)
                    groups = [texts[i : i + 32] for i in range(0, len(texts), 32)]
                    for group, encoded in zip(
                        groups,
                        pool.map(encode_extension_documents, groups),
                        strict=True,
                    ):
                        train.write(encoded)
                        documents["train"] += len(group)
                        token_counts["train"] += len(encoded) // 2
                    if token_counts["train"] >= next_progress:
                        print(
                            f"Prepared {token_counts['train']:,} training tokens",
                            flush=True,
                        )
                        next_progress += 25_000_000
                    if token_counts["train"] >= target:
                        break
                if remaining_base_documents:
                    raise ValueError(
                        "The first shard ended before the base document prefix"
                    )
                if token_counts["train"] >= target:
                    break

        manifest = {
            **base,
            "documents": documents,
            "tokens": token_counts,
            "extension": {
                "shards": processed_shards,
                "base_train_tokens": base["tokens"]["train"],
                "target_train_tokens": target,
                "validation_sha256": hashlib.sha256(base_val.read_bytes()).hexdigest(),
            },
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        verify_extension(staging)
        staging.rename(LARGE_GRID_OUTPUT_DIR)

    volume.commit()
    return manifest


@app.local_entrypoint()
def main(grid: bool = False, large_grid: bool = False):
    if grid and large_grid:
        raise ValueError("Select either --grid or --large-grid")
    prepare = prepare_large_grid.remote() if large_grid else prepare_sample.remote(grid)
    print(json.dumps(prepare, indent=2))
