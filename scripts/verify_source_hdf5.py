"""Verify a downloaded HDF5 source and record its local checksum."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


SOURCES = {
    "sift_128": ("sift-128-euclidean.hdf5", 128, 1_000_000),
    "gist_960": ("gist-960-euclidean.hdf5", 960, 1_000_000),
    "deep_96": ("deep-image-96-angular.hdf5", 96, 1_000_000),
    "glove_100": ("glove-100-angular.hdf5", 100, 400_000),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    args = parser.parse_args()
    name, dimension, minimum_rows = SOURCES[args.dataset]
    directory = args.data_dir / args.dataset / "source"
    final = directory / name
    partial = directory / (name + ".part")
    if final.exists() and partial.exists():
        raise FileExistsError("Both final and partial source files exist; no file will be overwritten")
    path = final if final.exists() else partial
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as source:
        if "train" not in source or "test" not in source:
            raise ValueError("Source is missing train or test vectors")
        train, test = source["train"], source["test"]
        if train.ndim != 2 or test.ndim != 2 or train.shape[1] != dimension or test.shape[1] != dimension:
            raise ValueError("Source dimensions do not match the dataset family")
        if len(train) < minimum_rows or len(test) < 100:
            raise ValueError("Source has too few train vectors or test queries")
        if not np.issubdtype(train.dtype, np.number) or not np.issubdtype(test.dtype, np.number):
            raise ValueError("Vector arrays must be numeric")
        for array in (train, test):
            for index in (0, len(array) // 2, len(array) - 1):
                if not np.isfinite(array[index]).all():
                    raise ValueError("Non-finite values in sampled vectors")
        details = {
            "source_url": f"https://ann-benchmarks.com/{name}",
            "filename": name,
            "size_bytes": path.stat().st_size,
            "sha256": digest(path),
            "train_shape": list(train.shape),
            "train_dtype": str(train.dtype),
            "test_shape": list(test.shape),
            "test_dtype": str(test.dtype),
            "hdf5_keys": sorted(source.keys()),
            "validation": "HDF5 open, required shapes, numeric types, sampled finite vectors, local SHA-256",
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    if path == partial:
        partial.rename(final)
    receipt = directory / (name + ".verification.json")
    if receipt.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if previous.get("sha256") != details["sha256"]:
            raise ValueError("Existing verification receipt has a different checksum")
    else:
        receipt.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: details[key] for key in ("filename", "size_bytes", "sha256", "train_shape", "test_shape")}, indent=2))


if __name__ == "__main__":
    main()
