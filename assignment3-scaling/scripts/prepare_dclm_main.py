"""Tokenize one pinned DCLM directory into sharded uint16 token files for the main run.

Each parquet file of the directory is tokenized in its own Modal CPU container and written as
``train/shard_XXXXX.bin`` (documents in file order, each followed by <|endoftext|>), next to a
small per-shard JSON with document/token counts and a SHA-256. ``finalize`` then copies the fixed
validation split of the earlier experiments, checks every shard, and writes ``manifest.json``.

Validation safety: the validation documents all came from the first parquet file, chosen by a
``random.Random(SPLIT_SEED)`` draw per non-empty document (draw < 0.1 -> validation). File 0
replays exactly that draw sequence and drops every document with a draw < 0.1, so no
validation document can appear in training. Later files contain no validation documents and are
kept whole.

    uv run modal run scripts/prepare_dclm_main.py --limit 2        # pilot on the first 2 files
    uv run modal run scripts/prepare_dclm_main.py                  # every file of the directory
    uv run modal run scripts/prepare_dclm_main.py --repair         # re-check shards, redo bad ones
"""

import json
from functools import lru_cache
from pathlib import Path

import modal

DATASET = "mlfoundations/dclm-baseline-1.0-parquet"
REVISION = "817d6752765f6a41261085171dd546b104f60626"
DIRECTORY = (
    "filtered/OH_eli5_vs_rw_v2_bigram_200k_train/"
    "fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train/processed_data/"
    "global-shard_01_of_10/local-shard_0_of_10"
)
FIRST_FILE = f"{DIRECTORY}/shard_00000000_processed.parquet"
SPLIT_SEED = 67
VAL_FRACTION = 0.1
END_OF_TEXT = "<|endoftext|>"
VOLUME_ROOT = Path("/data")
SOURCE_VAL_DIR = VOLUME_ROOT / "dclm-isoflops-v1"
OUTPUT_DIR = VOLUME_ROOT / "dclm-main-v1"
TOKENIZER_PATH = Path("/root/owt_bpe_profiled.pkl")
WORKERS_PER_CONTAINER = 8
# Parallel containers; also keeps the load on the Hugging Face CDN moderate.
MAX_CONTAINERS = 24

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub", "numpy", "pyarrow", "regex"
)
if modal.is_local():
    assignment1 = Path(__file__).resolve().parents[2] / "assignment1-basics"
    image = image.add_local_file(
        assignment1 / "cs336_basics/tokenizer.py", "/root/tokenizer.py"
    ).add_local_file(assignment1 / "data/owt_bpe_profiled.pkl", str(TOKENIZER_PATH))
app = modal.App("cs336-a3-dclm-main-data")
volume = modal.Volume.from_name("cs336-a3-dclm")


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizer import Tokenizer

    tokenizer = Tokenizer.from_files(TOKENIZER_PATH, TOKENIZER_PATH, special_tokens=[END_OF_TEXT])
    (eos,) = tokenizer.encode(END_OF_TEXT)
    return tokenizer, eos


def _encode_documents(texts: list[str]) -> bytes:
    import numpy as np

    tokenizer, eos = _tokenizer()
    tokens: list[int] = []
    for text in texts:
        tokens.extend(tokenizer.encode(text))
        tokens.append(eos)
    return np.asarray(tokens, dtype="<u2").tobytes()


def _source() -> dict:
    import hashlib

    return {
        "dataset": DATASET,
        "revision": REVISION,
        "directory": DIRECTORY,
        "split_seed": SPLIT_SEED,
        "tokenizer_sha256": hashlib.sha256(TOKENIZER_PATH.read_bytes()).hexdigest(),
    }


@app.function(image=image, timeout=600)
def list_files() -> list[str]:
    from huggingface_hub import HfApi

    files = sorted(
        path
        for path in HfApi().list_repo_files(DATASET, repo_type="dataset", revision=REVISION, token=False)
        if path.startswith(f"{DIRECTORY}/") and path.endswith(".parquet")
    )
    if not files or files[0] != FIRST_FILE:
        raise ValueError("Unexpected DCLM directory listing")
    return files


@app.function(
    image=image,
    volumes={str(VOLUME_ROOT): volume},
    cpu=WORKERS_PER_CONTAINER,
    memory=8192,
    timeout=3600,
    retries=2,
    max_containers=MAX_CONTAINERS,
)
def tokenize_file(index: int, path: str) -> dict:
    """Tokenize one parquet file into train/shard_{index}.bin (idempotent)."""
    import hashlib
    import random
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from time import perf_counter

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    shard_dir = OUTPUT_DIR / "train"
    bin_path = shard_dir / f"shard_{index:05d}.bin"
    meta_path = shard_dir / f"shard_{index:05d}.json"
    volume.reload()
    if meta_path.exists():
        return json.loads(meta_path.read_text())

    start = perf_counter()
    local = hf_hub_download(DATASET, path, repo_type="dataset", revision=REVISION, token=False)
    download_seconds = perf_counter() - start
    split_rng = random.Random(SPLIT_SEED) if path == FIRST_FILE else None
    documents = dropped_for_val = special_removed = 0
    digest = hashlib.sha256()
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = bin_path.with_suffix(".bin.tmp")
    n_bytes = 0
    with (
        tmp_path.open("wb") as out,
        ProcessPoolExecutor(max_workers=WORKERS_PER_CONTAINER, mp_context=get_context("fork")) as pool,
    ):
        for batch in pq.ParquetFile(local).iter_batches(batch_size=1024, columns=["text"]):
            texts = []
            for text in batch.column(0).to_pylist():
                if not text or not text.strip():
                    continue
                # Same draw order as the original split: one draw per non-empty document.
                if split_rng is not None and split_rng.random() < VAL_FRACTION:
                    dropped_for_val += 1
                    continue
                # A literal "<|endoftext|>" in web text would be encoded as the document separator
                # and split the document; strip it so every document ends with exactly one EOS.
                if END_OF_TEXT in text:
                    special_removed += text.count(END_OF_TEXT)
                    text = text.replace(END_OF_TEXT, "")
                    if not text.strip():
                        continue
                texts.append(text)
            groups = [texts[i : i + 32] for i in range(0, len(texts), 32)]
            for encoded in pool.map(_encode_documents, groups):
                out.write(encoded)
                digest.update(encoded)
                n_bytes += len(encoded)
            documents += len(texts)
    tmp_path.replace(bin_path)
    meta = {
        "index": index,
        "file": path,
        "documents": documents,
        "dropped_for_validation": dropped_for_val,
        "special_strings_removed": special_removed,
        "tokens": n_bytes // 2,
        "sha256": digest.hexdigest(),
        "download_seconds": round(download_seconds, 1),
        "seconds": round(perf_counter() - start, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    print(json.dumps(meta), flush=True)
    return meta


@app.function(image=image, volumes={str(VOLUME_ROOT): volume}, cpu=2, memory=4096, timeout=1800, max_containers=MAX_CONTAINERS)
def check_shard(index: int, remove_bad: bool) -> dict:
    """Compare a shard's EOS count with its document count; optionally delete a bad shard."""
    import numpy as np

    volume.reload()
    _, eos = _tokenizer()
    bin_path = OUTPUT_DIR / "train" / f"shard_{index:05d}.bin"
    meta_path = OUTPUT_DIR / "train" / f"shard_{index:05d}.json"
    if not meta_path.exists():
        return {"index": index, "status": "missing"}
    meta = json.loads(meta_path.read_text())
    eos_count = int((np.memmap(bin_path, dtype="<u2", mode="r") == eos).sum())
    result = {"index": index, "documents": meta["documents"], "eos": eos_count}
    result["status"] = "ok" if eos_count == meta["documents"] else "bad"
    if result["status"] == "bad" and remove_bad:
        meta_path.unlink()
        bin_path.unlink()
        volume.commit()
        result["status"] = "removed"
    return result


@app.function(image=image, volumes={str(VOLUME_ROOT): volume}, cpu=4, memory=8192, timeout=3600)
def finalize(files: list[str]) -> dict:
    """Copy the fixed validation split, verify every shard, and write manifest.json."""
    import hashlib
    import shutil

    import numpy as np

    volume.reload()
    tokenizer, eos = _tokenizer()
    vocab_size = max(tokenizer.vocab) + 1

    previous = OUTPUT_DIR / "manifest.json"
    if SOURCE_VAL_DIR.exists():
        source_manifest = json.loads((SOURCE_VAL_DIR / "manifest.json").read_text())
        if source_manifest["eos_token_id"] != eos or source_manifest["vocab_size"] != vocab_size:
            raise ValueError("Tokenizer differs from the one used for the validation split")
        val_src = SOURCE_VAL_DIR / "val.bin"
        shutil.copyfile(val_src, OUTPUT_DIR / "val.bin")
        val_sha = hashlib.sha256(val_src.read_bytes()).hexdigest()
        val_counts = {"documents": source_manifest["documents"]["val"], "tokens": source_manifest["tokens"]["val"]}

        # The earlier experiments' training stream is the first file's training documents in
        # order, so shard 0 must reproduce it byte for byte; this proves validation documents
        # were dropped.
        old_train = np.memmap(SOURCE_VAL_DIR / "train.bin", dtype="<u2", mode="r")
        shard0 = np.memmap(OUTPUT_DIR / "train" / "shard_00000.bin", dtype="<u2", mode="r")
        overlap = min(len(old_train), len(shard0))
        if not np.array_equal(old_train[:overlap], shard0[:overlap]):
            raise ValueError("Shard 0 does not reproduce the earlier training stream")
        print(f"Shard 0 matches the earlier training stream over {overlap:,} tokens", flush=True)
    else:
        # The source split was deleted after the first finalize (2026-12-03, verified then);
        # check the copy against the hash recorded in the previous manifest instead.
        prior = json.loads(previous.read_text())
        val_sha = prior["validation"]["sha256"]
        val_counts = {"documents": prior["documents"]["val"], "tokens": prior["tokens"]["val"]}
    if hashlib.sha256((OUTPUT_DIR / "val.bin").read_bytes()).hexdigest() != val_sha:
        raise ValueError("Validation split differs from its recorded hash")

    shards = []
    for index, path in enumerate(files):
        meta = json.loads((OUTPUT_DIR / "train" / f"shard_{index:05d}.json").read_text())
        if meta["file"] != path:
            raise ValueError(f"Shard {index} was built from {meta['file']}, expected {path}")
        bin_path = OUTPUT_DIR / "train" / f"shard_{index:05d}.bin"
        if bin_path.stat().st_size != meta["tokens"] * 2:
            raise ValueError(f"{bin_path.name} size does not match its metadata")
        tokens = np.memmap(bin_path, dtype="<u2", mode="r")
        if int(tokens.max()) >= vocab_size or int(tokens[-1]) != eos:
            raise ValueError(f"Invalid token IDs in {bin_path.name}")
        if int((tokens == eos).sum()) != meta["documents"]:
            raise ValueError(f"{bin_path.name} document count does not match its EOS count")
        meta.setdefault("special_strings_removed", 0)  # shards whose EOS count matched had none
        shards.append({k: meta[k] for k in ("file", "documents", "dropped_for_validation", "special_strings_removed", "tokens", "sha256")}
                      | {"path": f"train/shard_{index:05d}.bin"})

    manifest = {
        "source": _source(),
        "dtype": "uint16-le",
        "vocab_size": vocab_size,
        "eos_token_id": eos,
        "documents": {"train": sum(s["documents"] for s in shards), "val": val_counts["documents"]},
        "tokens": {"train": sum(s["tokens"] for s in shards), "val": val_counts["tokens"]},
        "validation": {"copied_from": str(SOURCE_VAL_DIR), "sha256": val_sha},
        "train_shards": shards,
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    return {k: v for k, v in manifest.items() if k != "train_shards"} | {"num_shards": len(shards)}


@app.local_entrypoint()
def main(limit: int = 0, repair: bool = False):
    files = list_files.remote()
    if limit:
        files = files[:limit]
    if repair:
        # Delete shards with extra EOS tokens (literal "<|endoftext|>" in the text, from before
        # stripping was added); the run below re-tokenizes exactly those files.
        results = list(check_shard.starmap([(i, True) for i in range(len(files))]))
        removed = [r["index"] for r in results if r["status"] == "removed"]
        missing = [r["index"] for r in results if r["status"] == "missing"]
        print(f"Checked {len(results)} shards: removed {removed}, missing {missing}", flush=True)
    print(f"Tokenizing {len(files)} DCLM parquet files with up to {MAX_CONTAINERS} containers", flush=True)
    metas = list(tokenize_file.starmap(list(enumerate(files))))
    total = sum(m["tokens"] for m in metas)
    seconds = sum(m["seconds"] for m in metas)
    print(f"Tokenized {total:,} tokens from {sum(m['documents'] for m in metas):,} documents "
          f"({seconds / 3600:.2f} container-hours)", flush=True)
    print(json.dumps(finalize.remote(files), indent=2))
