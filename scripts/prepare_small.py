"""Prepare only the small profile without downloading complete HDF5 sources."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
from collections import OrderedDict
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
import numpy as np

from prepare_hdf5 import copy_array, prepare_file, sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pabp.search import make_labels, metadata_filename  # noqa: E402


COHERE_REPOSITORY = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3"
COHERE_REVISION = "ade45fb52bd549f5e8c065636fe4160a43c2af36"
SOURCE_URLS = {
    "sift_128": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "gist_960": "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
    "deep_96": "https://ann-benchmarks.com/deep-image-96-angular.hdf5",
    "glove_100": "https://ann-benchmarks.com/glove-100-angular.hdf5",
}
DIMENSIONS = {"sift_128": 128, "gist_960": 960, "deep_96": 96,
              "glove_100": 100, "cohere_wikipedia": 1024}
METRICS = {"sift_128": "l2", "gist_960": "l2", "deep_96": "ip",
           "glove_100": "ip", "cohere_wikipedia": "ip"}


class HTTPRangeReader(io.RawIOBase):
    """Seekable, bounded-memory HTTP reader that refuses full-file responses."""

    def __init__(self, url: str, max_transfer_bytes: int, block_bytes: int = 4 * 1024 * 1024):
        self.url = url
        self.max_transfer_bytes = max_transfer_bytes
        self.block_bytes = block_bytes
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.position = 0
        self.bytes_transferred = 0
        self.range_requests = 0
        probe = Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
        with urlopen(probe, timeout=60) as response:
            if response.status != 206:
                raise OSError(f"Source does not support HTTP byte ranges: {url}")
            content_range = response.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise OSError("Source omitted Content-Range total size")
            self.size = int(content_range.rsplit("/", 1)[1])
            self.etag = response.headers.get("ETag")
            self.last_modified = response.headers.get("Last-Modified")
            response.read(1)
        self.bytes_transferred = 1
        self.range_requests = 1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self.position + offset
        elif whence == os.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError("Invalid seek mode")
        if target < 0:
            raise ValueError("Negative file position")
        self.position = target
        return target

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_bytes
        end = min(start + self.block_bytes, self.size) - 1
        expected = end - start + 1
        if self.bytes_transferred + expected > self.max_transfer_bytes:
            raise OSError("Remote transfer limit reached before subset preparation completed")
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=120) as response:
            if response.status != 206 or response.headers.get("Content-Range", "").split("/")[0] != f"bytes {start}-{end}":
                raise OSError("Source returned an unexpected byte range")
            data = response.read(expected + 1)
        if len(data) != expected:
            raise OSError("Short or oversized HTTP range response")
        self.bytes_transferred += len(data)
        self.range_requests += 1
        self.cache[index] = data
        if len(self.cache) > 4:
            self.cache.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        remaining = min(size, self.size - self.position)
        chunks = []
        while remaining:
            block_index, offset = divmod(self.position, self.block_bytes)
            block = self._block(block_index)
            part = block[offset : offset + remaining]
            chunks.append(part)
            self.position += len(part)
            remaining -= len(part)
        return b"".join(chunks)

    def readinto(self, buffer: bytearray) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.exists() else 0


def preflight(data_dir: Path, results_dir: Path, expected_bytes: int,
              minimum_free_bytes: int, maximum_project_bytes: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(data_dir).free
    if free - expected_bytes < minimum_free_bytes:
        raise OSError("Preparation would violate the minimum free-space reserve")
    if directory_size(data_dir) + directory_size(results_dir) + expected_bytes > maximum_project_bytes:
        raise OSError("Preparation would exceed the combined data-and-results size limit")


def verify_arrays(destination: Path, count: int, queries: int, dimension: int, normalized: bool) -> dict[str, str]:
    checksums = {}
    for name, rows in (("base.npy", count), ("queries.npy", queries)):
        path = destination / name
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.shape != (rows, dimension) or array.dtype != np.float32:
            raise ValueError(f"Prepared array has incorrect shape or type: {path}")
        for start in range(0, rows, 4096):
            block = array[start : start + 4096]
            if not np.isfinite(block).all():
                raise ValueError(f"Non-finite vector values in {path}")
            if normalized and not np.allclose(np.linalg.norm(block, axis=1), 1.0, atol=1e-4):
                raise ValueError(f"Vectors are not unit-normalized in {path}")
        checksums[name] = sha256(path)
    return checksums


def prepare_hdf5_remote(dataset: str, count: int, queries: int, data_dir: Path, max_transfer_bytes: int) -> None:
    destination = data_dir / dataset / "prepared"
    temporary = destination.with_name("prepared.partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError(f"Prepared or partial directory already exists for {dataset}")
    source = HTTPRangeReader(SOURCE_URLS[dataset], max_transfer_bytes)
    print(f"{dataset}: source size {source.size / 1e9:.2f} GB; reading selected byte ranges only", flush=True)
    with h5py.File(source, "r") as handle:
        base, test = handle["train"], handle["test"]
        dimension = DIMENSIONS[dataset]
        if base.ndim != 2 or test.ndim != 2 or base.shape[1] != dimension or test.shape[1] != dimension:
            raise ValueError("Source dimensions do not match the registered dataset family")
        if len(base) < count or len(test) < queries:
            raise ValueError("Source contains fewer vectors or queries than requested")
        temporary.mkdir(parents=True)
        copy_array(base, temporary / "base.npy", count, METRICS[dataset] == "ip")
        copy_array(test, temporary / "queries.npy", queries, METRICS[dataset] == "ip")
    checksums = verify_arrays(temporary, count, queries, dimension, METRICS[dataset] == "ip")
    manifest = {
        "dataset_id": dataset, "profile": "small", "source_kind": "http_range_hdf5",
        "source_url": SOURCE_URLS[dataset], "source_size_bytes": source.size,
        "source_etag": source.etag, "source_last_modified": source.last_modified,
        "source_bytes_transferred": source.bytes_transferred,
        "source_range_requests": source.range_requests,
        "selection_rule": "first N train vectors and first Q test vectors, in source order",
        "base_count": count, "query_count": queries, "dimension": dimension,
        "metric": METRICS[dataset], "normalization": "unit L2 norm" if METRICS[dataset] == "ip" else "none",
        "base_sha256": checksums["base.npy"], "queries_sha256": checksums["queries.npy"],
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(f"{dataset}: prepared {count} base vectors and {queries} queries; transferred {source.bytes_transferred / 1e6:.1f} MB", flush=True)


def prepare_cohere(count: int, queries: int, data_dir: Path) -> None:
    cache_dir = data_dir / "_cache" / f"cohere_small_{os.getpid()}"
    cache_dir.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HOME"] = str(cache_dir)
    try:
        from datasets import load_dataset
        import datasets
    except ImportError as error:
        raise RuntimeError("Install the pinned requirements to stream Cohere Wikipedia") from error
    dataset = "cohere_wikipedia"
    destination = data_dir / dataset / "prepared"
    temporary = destination.with_name("prepared.partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError("Prepared or partial Cohere directory already exists")
    stream = load_dataset(COHERE_REPOSITORY, "simple", split="train", streaming=True,
                          revision=COHERE_REVISION)
    temporary.mkdir(parents=True)
    base = np.lib.format.open_memmap(temporary / "base.npy", mode="w+", dtype=np.float32, shape=(count, 1024))
    test = np.lib.format.open_memmap(temporary / "queries.npy", mode="w+", dtype=np.float32, shape=(queries, 1024))
    base_source_ids = set()
    with (temporary / "base_source_ids.txt").open("w", encoding="utf-8") as base_ids, \
         (temporary / "query_source_ids.txt").open("w", encoding="utf-8") as query_ids:
        iterator = iter(stream)
        for position in range(count + queries):
            row = next(iterator)
            source_id = str(row["_id"])
            vector = np.asarray(row["emb"], dtype=np.float32)
            if vector.shape != (1024,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid Cohere embedding at streamed row {position}")
            norm = np.linalg.norm(vector)
            if norm == 0:
                raise ValueError("Zero-length Cohere embedding")
            vector /= norm
            if position < count:
                base[position] = vector
                base_ids.write(source_id + "\n")
                base_source_ids.add(source_id)
            else:
                if source_id in base_source_ids:
                    raise ValueError("A streamed query ID is also present in the base subset")
                test[position - count] = vector
                query_ids.write(source_id + "\n")
    base.flush()
    test.flush()
    checksums = verify_arrays(temporary, count, queries, 1024, True)
    manifest = {
        "dataset_id": dataset, "profile": "small", "source_kind": "huggingface_stream",
        "source_repository": COHERE_REPOSITORY, "source_revision": COHERE_REVISION,
        "source_configuration": "simple", "source_split": "train",
        "selection_rule": "first N rows for base and following Q disjoint rows for queries",
        "base_count": count, "query_count": queries, "dimension": 1024,
        "metric": "ip", "normalization": "unit L2 norm",
        "datasets_version": datasets.__version__,
        "base_sha256": checksums["base.npy"], "queries_sha256": checksums["queries.npy"],
        "base_source_ids_sha256": sha256(temporary / "base_source_ids.txt"),
        "query_source_ids_sha256": sha256(temporary / "query_source_ids.txt"),
    }
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    shutil.rmtree(cache_dir)
    print(f"{dataset}: prepared {count} base vectors and {queries} disjoint queries", flush=True)


def prepare_metadata(dataset: str, count: int, data_dir: Path, seed: int = 42) -> None:
    base_file = data_dir / dataset / "prepared" / "base.npy"
    base = np.load(base_file, mmap_mode="r", allow_pickle=False)
    if len(base) != count:
        raise ValueError(f"Prepared vector count does not match the small profile for {dataset}")
    base_digest = sha256(base_file)
    directory = data_dir / dataset / "metadata" / "small"
    directory.mkdir(parents=True, exist_ok=True)
    for distribution in ("random", "correlated"):
        for selectivity in (0.5, 0.1, 0.01, 0.001):
            path = directory / metadata_filename(distribution, selectivity, seed, base_digest)
            if path.exists():
                existing = np.load(path, allow_pickle=False)
                if existing.dtype != np.bool_ or len(existing) != count or int(existing.sum()) != round(count * selectivity):
                    raise ValueError(f"Existing metadata failed validation: {path}")
                continue
            labels = make_labels(base, selectivity, distribution, seed)
            temporary = path.with_suffix(".partial.npy")
            if temporary.exists():
                raise FileExistsError(f"Incomplete metadata file exists: {temporary}")
            np.save(temporary, labels)
            temporary.replace(path)
    print(f"{dataset}: verified eight metadata masks", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DIMENSIONS), default="all")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--min-free-gb", type=float, default=25)
    parser.add_argument("--max-project-gb", type=float, default=20)
    parser.add_argument("--max-transfer-gb", type=float, default=2)
    args = parser.parse_args()
    if args.queries < 1:
        raise ValueError("Query count must be positive")
    profiles = json.loads((Path(__file__).resolve().parents[1] / "configs" / "profiles.json").read_text())
    selection = list(DIMENSIONS) if args.dataset == "all" else [args.dataset]
    for dataset in selection:
        count = profiles["small"][dataset]
        destination = args.data_dir / dataset / "prepared"
        if destination.exists():
            verify_arrays(destination, count, args.queries, DIMENSIONS[dataset], METRICS[dataset] == "ip")
            print(f"{dataset}: prepared arrays verified; no files overwritten", flush=True)
            prepare_metadata(dataset, count, args.data_dir)
            continue
        expected = int((count + args.queries) * DIMENSIONS[dataset] * 4 * 1.1)
        preflight(args.data_dir, args.results_dir, expected,
                  int(args.min_free_gb * 1e9), int(args.max_project_gb * 1e9))
        if dataset == "cohere_wikipedia":
            prepare_cohere(count, args.queries, args.data_dir)
        else:
            source_path = args.data_dir / dataset / "source" / Path(SOURCE_URLS[dataset]).name
            if source_path.is_file():
                prepare_file(source_path, destination, dataset, count, args.queries,
                             METRICS[dataset], SOURCE_URLS[dataset])
                verify_arrays(destination, count, args.queries, DIMENSIONS[dataset], METRICS[dataset] == "ip")
                print(f"{dataset}: prepared from verified local HDF5 source", flush=True)
            else:
                prepare_hdf5_remote(dataset, count, args.queries, args.data_dir,
                                    int(args.max_transfer_gb * 1e9))
        prepare_metadata(dataset, count, args.data_dir)


if __name__ == "__main__":
    main()
