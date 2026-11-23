"""Prepare a benchmark profile from local vectors or bounded remote sources."""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path
from contextlib import contextmanager
from urllib.request import Request, urlopen

import h5py
import numpy as np

from prepare_hdf5 import copy_array, prepare_file, sha256

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pabp.search import make_labels, metadata_filename  # noqa: E402


COHERE_REPOSITORY = "CohereLabs/wikipedia-2023-11-embed-multilingual-v3"
COHERE_REVISION = "ade45fb52bd549f5e8c065636fe4160a43c2af36"
COHERE_SHARD_BYTES = (212459650, 212528535, 213504719, 212383438, 210868082, 207743131, 98362855)
COHERE_ROOT = f"https://huggingface.co/datasets/{COHERE_REPOSITORY}/resolve/{COHERE_REVISION}/simple"
SOURCE_URLS = {
    "sift_128": "https://ann-benchmarks.com/sift-128-euclidean.hdf5",
    "gist_960": "https://ann-benchmarks.com/gist-960-euclidean.hdf5",
    "deep_96": "https://ann-benchmarks.com/deep-image-96-angular.hdf5",
    "glove_100": "https://ann-benchmarks.com/glove-100-angular.hdf5",
}
HDF5_SOURCE_BYTES = {"sift_128": 525128288, "gist_960": 3844648288,
                     "deep_96": 3848008288, "glove_100": 485413888}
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


def prepared_path(data_dir: Path, dataset: str, profile: str) -> Path:
    name = "prepared" if profile == "small" else f"prepared_{profile}"
    return data_dir / dataset / name


def prepare_hdf5_remote(dataset: str, count: int, queries: int, destination: Path, max_transfer_bytes: int) -> None:
    temporary = destination.with_name(destination.name + ".partial")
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
        "dataset_id": dataset, "source_kind": "http_range_hdf5",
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


def download_source(url: str, path: Path, expected: int) -> None:
    subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error",
         "--connect-timeout", "30", "--max-time", "1800",
         "--max-filesize", str(expected), "--output", str(path), url],
        check=True,
    )
    if path.stat().st_size != expected:
        raise ValueError(f"Downloaded source size differs from its recorded size: {url}")


@contextmanager
def cohere_shard(data_dir: Path, number: int, cache: Path):
    name = f"{number:04d}.parquet"
    expected = COHERE_SHARD_BYTES[number]
    local = data_dir / "cohere_wikipedia" / "source" / name
    path = local if local.is_file() else cache / name
    url = f"{COHERE_ROOT}/{name}"
    if path != local:
        download_source(url, path, expected)
    try:
        if path.stat().st_size != expected:
            raise ValueError(f"Cohere shard size differs from the pinned source: {path}")
        yield path, {"url": url, "bytes": expected, "sha256": sha256(path)}
    finally:
        if path != local:
            path.unlink(missing_ok=True)


def prepare_cohere(count: int, queries: int, data_dir: Path, destination: Path,
                   max_transfer_bytes: int) -> None:
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=destination.parent) as work:
        work_dir = Path(work)
        output = work_dir / "arrays"
        output.mkdir()
        seen = set()
        shards = []
        transferred = 0
        for name, wanted, numbers in (
            ("base", count, range(len(COHERE_SHARD_BYTES) - 1)),
            ("query", queries, [len(COHERE_SHARD_BYTES) - 1]),
        ):
            filename = "base.npy" if name == "base" else "queries.npy"
            array = np.lib.format.open_memmap(output / filename, mode="w+",
                                               dtype=np.float32, shape=(wanted, 1024))
            written = 0
            with (output / f"{name}_source_ids.txt").open("w", encoding="utf-8") as ids:
                for number in numbers:
                    if written == wanted:
                        break
                    local = data_dir / "cohere_wikipedia" / "source" / f"{number:04d}.parquet"
                    if not local.is_file():
                        transferred += COHERE_SHARD_BYTES[number]
                        if transferred > max_transfer_bytes:
                            raise OSError("Cohere shard downloads would exceed the transfer limit")
                    with cohere_shard(data_dir, number, work_dir) as (path, provenance):
                        with pq.ParquetFile(path) as parquet:
                            for batch in parquet.iter_batches(batch_size=128, columns=["_id", "emb"]):
                                take = min(wanted - written, batch.num_rows)
                                vectors = np.asarray(batch.column("emb").slice(0, take).to_pylist(), dtype=np.float32)
                                if vectors.shape != (take, 1024) or not np.isfinite(vectors).all():
                                    raise ValueError("Invalid Cohere embedding dimensions or values")
                                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                                if not np.isfinite(norms).all() or np.any(norms == 0):
                                    raise ValueError("Invalid Cohere embedding norm")
                                batch_ids = batch.column("_id").slice(0, take).to_pylist()
                                for source_id in batch_ids:
                                    if not source_id or source_id in seen:
                                        raise ValueError(f"Invalid or repeated Cohere source ID: {source_id}")
                                    seen.add(source_id)
                                    ids.write(source_id + "\n")
                                array[written:written + take] = vectors / norms
                                written += take
                                if written == wanted:
                                    break
                    shards.append({"role": name, **provenance})
            array.flush()
            del array
            if written != wanted:
                raise ValueError(f"Cohere {name} needs {wanted} rows, found {written}")

        checksums = verify_arrays(output, count, queries, 1024, True)
        manifest = {
            "dataset_id": "cohere_wikipedia", "source_kind": "official_parquet_shards",
            "source_repository": COHERE_REPOSITORY, "source_revision": COHERE_REVISION,
            "source_configuration": "simple", "source_split": "train",
            "selection_rule": "Base prefix of shards 0000–0005; held-out query prefix of shard 0006",
            "base_count": count, "query_count": queries, "dimension": 1024,
            "metric": "ip", "normalization": "unit L2 norm",
            "source_shards": shards, "source_bytes_transferred": transferred,
            "base_sha256": checksums["base.npy"], "queries_sha256": checksums["queries.npy"],
            "base_source_ids_sha256": sha256(output / "base_source_ids.txt"),
            "query_source_ids_sha256": sha256(output / "query_source_ids.txt"),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)


def prepare_dataset(dataset: str, profile: str, count: int, queries: int,
                    data_dir: Path, results_dir: Path, min_free_gb: float,
                    max_project_gb: float, max_transfer_gb: float, download_hdf5: bool = False) -> Path:
    if not all(np.isfinite(value) and value >= 0 for value in
               (min_free_gb, max_project_gb, max_transfer_gb)):
        raise ValueError("Storage limits must be finite and nonnegative")
    destination = prepared_path(data_dir, dataset, profile)
    if destination.exists():
        print(f"{dataset}: reusing {destination}", flush=True)
        return destination
    expected = int((count + queries) * DIMENSIONS[dataset] * 4 * 1.1)
    if dataset == "cohere_wikipedia":
        expected += max(COHERE_SHARD_BYTES)
    else:
        url = SOURCE_URLS[dataset]
        source = data_dir / dataset / "source" / Path(url).name
        if download_hdf5 and not source.is_file():
            expected += HDF5_SOURCE_BYTES[dataset]
            if HDF5_SOURCE_BYTES[dataset] > max_transfer_gb * 1e9:
                raise OSError("Full HDF5 source would exceed the transfer limit")
    preflight(data_dir, results_dir, expected, int(min_free_gb * 1e9), int(max_project_gb * 1e9))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "cohere_wikipedia":
        prepare_cohere(count, queries, data_dir, destination, int(max_transfer_gb * 1e9))
    else:
        if source.is_file():
            prepare_file(source, destination, dataset, count, queries, METRICS[dataset],
                         url, DIMENSIONS[dataset])
        elif download_hdf5:
            with tempfile.TemporaryDirectory(prefix=".source-", dir=destination.parent) as work:
                download = Path(work) / source.name
                download_source(url, download, HDF5_SOURCE_BYTES[dataset])
                prepare_file(download, destination, dataset, count, queries, METRICS[dataset],
                             url, DIMENSIONS[dataset])
        else:
            prepare_hdf5_remote(dataset, count, queries, destination, int(max_transfer_gb * 1e9))
    print(f"{dataset}: prepared {count:,} base vectors and {queries:,} queries in {destination}", flush=True)
    return destination


def predicate_mask(base: np.ndarray, file: Path, selectivity: float,
                   distribution: str, seed: int) -> np.ndarray:
    if file.exists():
        labels = np.load(file, allow_pickle=False)
    else:
        labels = make_labels(base, selectivity, distribution, seed)
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=file.parent) as temporary:
            candidate = Path(temporary) / file.name
            np.save(candidate, labels)
            candidate.replace(file)
    if labels.dtype != np.bool_ or labels.shape != (len(base),) or int(labels.sum()) != round(len(base) * selectivity):
        raise ValueError(f"Invalid eligibility mask: {file}")
    return labels


def prepare_metadata(dataset: str, count: int, data_dir: Path, seed: int = 42, profile: str = "small") -> None:
    base_file = prepared_path(data_dir, dataset, profile) / "base.npy"
    base = np.load(base_file, mmap_mode="r", allow_pickle=False)
    if len(base) != count:
        raise ValueError(f"Prepared vector count does not match profile {profile} for {dataset}")
    base_digest = sha256(base_file)
    directory = data_dir / dataset / "metadata" / profile
    for distribution in ("random", "correlated"):
        for selectivity in (0.5, 0.1, 0.01, 0.001):
            path = directory / metadata_filename(distribution, selectivity, seed, base_digest)
            predicate_mask(base, path, selectivity, distribution, seed)
    print(f"{dataset}: verified eight metadata masks", flush=True)


def add_storage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--min-free-gb", type=float, default=25)
    parser.add_argument("--max-project-gb", type=float, default=20)
    parser.add_argument("--max-transfer-gb", type=float, default=2)
    parser.add_argument("--download-hdf5", action="store_true",
                        help="Allow a bounded whole ANN-Benchmarks HDF5 transfer if the local file is missing")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *DIMENSIONS), default="all")
    parser.add_argument("--profile", choices=("small", "medium", "large", "scale"), default="small")
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    add_storage_options(parser)
    args = parser.parse_args()
    if args.queries < 1:
        raise ValueError("Query count must be positive")
    profiles = json.loads((Path(__file__).resolve().parents[1] / "configs" / "profiles.json").read_text())
    selection = list(DIMENSIONS) if args.dataset == "all" else [args.dataset]
    for dataset in selection:
        count = profiles[args.profile][dataset]
        destination = prepare_dataset(
            dataset, args.profile, count, args.queries, args.data_dir, args.results_dir,
            args.min_free_gb, args.max_project_gb, args.max_transfer_gb, args.download_hdf5,
        )
        queries = np.load(destination / "queries.npy", mmap_mode="r", allow_pickle=False)
        if len(queries) < args.queries:
            raise ValueError(f"Existing {destination} has only {len(queries)} queries")
        verify_arrays(destination, count, len(queries), DIMENSIONS[dataset], METRICS[dataset] == "ip")
        del queries
        prepare_metadata(dataset, count, args.data_dir, profile=args.profile)


if __name__ == "__main__":
    main()
