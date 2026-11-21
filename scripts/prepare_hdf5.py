"""Extract a bounded ANN-Benchmarks HDF5 subset into memory-mappable arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_array(source: h5py.Dataset, destination: Path, count: int, normalize: bool) -> None:
    target = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32,
                                       shape=(count, source.shape[1]))
    for start in range(0, count, 4096):
        end = min(start + 4096, count)
        block = np.asarray(source[start:end], dtype=np.float32)
        if normalize:
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("Cosine preparation found a zero-length vector")
            block /= norms
        target[start:end] = block
    target.flush()


def download_hdf5(url: str, destination: Path) -> Path:
    if not url.startswith(("https://", "http://")):
        raise ValueError("Dataset URL must use HTTP or HTTPS")
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    try:
        with urlopen(url) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def prepare_file(source: Path, destination: Path, dataset: str, vectors: int,
                 queries: int, metric: str, source_url: str) -> None:
    if vectors < 1 or queries < 1:
        raise ValueError("Vector and query counts must be positive")
    if destination.exists():
        raise FileExistsError(f"Prepared directory already exists: {destination}")
    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Incomplete preparation exists: {temporary}; remove it before retrying")
    with h5py.File(source, "r") as handle:
        if "train" not in handle or "test" not in handle:
            raise ValueError("Expected HDF5 datasets named 'train' and 'test'")
        base, query_array = handle["train"], handle["test"]
        if base.ndim != 2 or query_array.ndim != 2 or base.shape[1] != query_array.shape[1]:
            raise ValueError("Train and test arrays need matching vector dimensions")
        if len(base) < vectors or len(query_array) < queries:
            raise ValueError("Source has fewer vectors or queries than requested")
        temporary.mkdir(parents=True)
        copy_array(base, temporary / "base.npy", vectors, metric == "ip")
        copy_array(query_array, temporary / "queries.npy", queries, metric == "ip")
        dimension = base.shape[1]
    manifest = {
        "dataset": dataset,
        "source_url": source_url,
        "source_sha256": sha256(source),
        "selection_rule": "first N train vectors and first Q test vectors, in source order",
        "base_count": vectors,
        "query_count": queries,
        "dimension": dimension,
        "metric": metric,
        "normalization": "unit L2 norm" if metric == "ip" else "none",
        "base_sha256": sha256(temporary / "base.npy"),
        "queries_sha256": sha256(temporary / "queries.npy"),
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local HDF5 file with train and test arrays")
    parser.add_argument("--dataset", required=True, help="Repository dataset ID")
    parser.add_argument("--vectors", type=int, required=True, help="First N base vectors to retain")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--metric", choices=("l2", "ip"), required=True)
    parser.add_argument("--source-url", required=True, help="Persistent URL of the original data source")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("PABP_DATA_DIR", Path(__file__).resolve().parents[2] / "data")))
    args = parser.parse_args()
    destination = args.data_dir / args.dataset / "prepared"
    prepare_file(args.source, destination, args.dataset, args.vectors, args.queries,
                 args.metric, args.source_url)
    print(destination)


if __name__ == "__main__":
    main()
