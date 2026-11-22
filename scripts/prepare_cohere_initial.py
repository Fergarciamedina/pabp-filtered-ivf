"""Prepare 10,000 Cohere Wikipedia vectors from one bounded source shard."""

from __future__ import annotations

import json
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_hdf5 import sha256
from prepare_small import COHERE_REPOSITORY, COHERE_REVISION, preflight


COUNT = 10_000
DIMENSION = 1024
BATCH_SIZE = 128
MAX_SHARD_BYTES = 300_000_000
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SOURCE_SHARD = DATA_DIR / "_cache" / "cohere_initial" / "0000.parquet"
SOURCE_URL = ("https://huggingface.co/datasets/" + COHERE_REPOSITORY + "/resolve/"
              + COHERE_REVISION + "/simple/0000.parquet")


def peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def main() -> None:
    destination = DATA_DIR / "cohere_wikipedia" / "initial_10k"
    temporary = destination.with_name("initial_10k.partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError("The Cohere initial extract or its partial directory already exists")
    if not SOURCE_SHARD.is_file():
        raise FileNotFoundError(SOURCE_SHARD)
    shard_bytes = SOURCE_SHARD.stat().st_size
    if shard_bytes > MAX_SHARD_BYTES:
        raise OSError(f"First Cohere shard is unexpectedly large: {shard_bytes} bytes")
    preflight(DATA_DIR, RESULTS_DIR, COUNT * DIMENSION * 4 + 1_000_000,
              25_000_000_000, 20_000_000_000)

    source = pq.ParquetFile(SOURCE_SHARD)
    if source.metadata.num_rows < COUNT:
        raise ValueError("First Cohere shard contains fewer than 10,000 records")
    if not {"_id", "emb"}.issubset(source.schema_arrow.names):
        raise ValueError("First Cohere shard lacks _id or emb")
    temporary.mkdir(parents=True)
    vectors = np.lib.format.open_memmap(temporary / "base.npy", mode="w+",
                                         dtype=np.float32, shape=(COUNT, DIMENSION))
    seen_ids: set[str] = set()
    written = 0
    with (temporary / "base_source_ids.txt").open("w", encoding="utf-8") as id_file:
        for batch in source.iter_batches(batch_size=BATCH_SIZE, columns=["_id", "emb"]):
            remaining = COUNT - written
            if remaining == 0:
                break
            take = min(batch.num_rows, remaining)
            ids = batch.column("_id").slice(0, take).to_pylist()
            embeddings = np.asarray(batch.column("emb").slice(0, take).to_pylist(), dtype=np.float32)
            if embeddings.shape != (take, DIMENSION) or not np.isfinite(embeddings).all():
                raise ValueError(f"Invalid 1024-dimensional embeddings near row {written}")
            norms = np.linalg.norm(embeddings, axis=1)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError(f"Invalid embedding norms near row {written}")
            embeddings /= norms[:, None]
            for source_id in ids:
                if not isinstance(source_id, str) or not source_id or source_id in seen_ids:
                    raise ValueError(f"Missing or duplicate source ID near row {written}")
                seen_ids.add(source_id)
                id_file.write(source_id + "\n")
            vectors[written : written + take] = embeddings
            written += take
            if written % 1_024 == 0 or written == COUNT:
                print(f"Prepared {written:,}/{COUNT:,} embeddings", flush=True)
    vectors.flush()
    del vectors
    if written != COUNT or len(seen_ids) != COUNT:
        raise ValueError(f"Prepared {written} unique embeddings; expected {COUNT}")

    saved = np.load(temporary / "base.npy", mmap_mode="r", allow_pickle=False)
    if saved.shape != (COUNT, DIMENSION) or saved.dtype != np.float32:
        raise ValueError("Saved Cohere vector shape or type is incorrect")
    for start in range(0, COUNT, 4096):
        block = saved[start : start + 4096]
        if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-4):
            raise ValueError("Saved Cohere vectors failed finite-value or unit-norm validation")
    del saved
    with (temporary / "base_source_ids.txt").open(encoding="utf-8") as id_file:
        if sum(1 for _ in id_file) != COUNT:
            raise ValueError("Saved Cohere source ID count is incorrect")

    manifest = {
        "dataset_id": "cohere_wikipedia", "profile": "initial_10k",
        "source_kind": "single_official_parquet_shard", "source_repository": COHERE_REPOSITORY,
        "source_revision": COHERE_REVISION, "source_configuration": "simple",
        "source_split": "train", "source_url": SOURCE_URL,
        "selection_rule": "first 10,000 rows of simple/0000.parquet in source order",
        "base_count": COUNT, "dimension": DIMENSION, "dtype": "float32",
        "metric": "ip", "normalization": "unit L2 norm",
        "batch_size": BATCH_SIZE, "source_shard_size_bytes": shard_bytes,
        "source_shard_sha256": sha256(SOURCE_SHARD),
        "pyarrow_version": __import__("pyarrow").__version__,
        "base_size_bytes": (temporary / "base.npy").stat().st_size,
        "base_sha256": sha256(temporary / "base.npy"),
        "base_source_ids_size_bytes": (temporary / "base_source_ids.txt").stat().st_size,
        "base_source_ids_sha256": sha256(temporary / "base_source_ids.txt"),
        "peak_process_rss_bytes": peak_rss_bytes(),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"count": COUNT, "vector_file_bytes": manifest["base_size_bytes"],
                      "peak_process_rss_bytes": manifest["peak_process_rss_bytes"]}), flush=True)


if __name__ == "__main__":
    main()
