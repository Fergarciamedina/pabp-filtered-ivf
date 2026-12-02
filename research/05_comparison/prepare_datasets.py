"""Dataset sources and bounded conversion of local benchmark vectors."""


from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from prepare_hdf5 import prepare_file, sha256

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


def download_source(url: str, path: Path, expected: int) -> None:
    subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error",
         "--connect-timeout", "30", "--max-time", "1800",
         "--max-filesize", str(expected), "--output", str(path), url],
        check=True,
    )
    if path.stat().st_size != expected:
        raise ValueError(f"Downloaded source size differs from its recorded size: {url}")


def prepare_cohere(count: int, queries: int, source_dir: Path, destination: Path) -> None:
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=destination.parent) as work:
        work_dir = Path(work)
        output = work_dir / "arrays"
        output.mkdir()
        seen = set()
        shards = []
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
                    path = source_dir / f"{number:04d}.parquet"
                    provenance = {"url": f"{COHERE_ROOT}/{path.name}", "bytes": path.stat().st_size,
                                  "sha256": sha256(path)}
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
            "source_shards": shards,
            "base_sha256": checksums["base.npy"], "queries_sha256": checksums["queries.npy"],
            "base_source_ids_sha256": sha256(output / "base_source_ids.txt"),
            "query_source_ids_sha256": sha256(output / "query_source_ids.txt"),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(destination)


def prepare_dataset(dataset: str, count: int, queries: int, source_dir: Path, destination: Path) -> None:
    """Stage the requested base and query prefixes from an already retained source."""
    if dataset == "cohere_wikipedia":
        prepare_cohere(count, queries, source_dir, destination)
    else:
        url = SOURCE_URLS[dataset]
        prepare_file(source_dir / url.rsplit("/", 1)[1], destination, dataset, count,
                     queries, METRICS[dataset], url, DIMENSIONS[dataset])
