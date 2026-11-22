"""Run the four filtered IVF methods on one prepared dataset and profile."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pabp.search import (  # noqa: E402
    bitmap_selector, build_ivf, build_pabp, exact_prefilter, faiss_bitmap,
    ivf_postfilter, list_ids, make_labels, metadata_filename, search_pabp,
)
from summarize import write_outputs, summarize  # noqa: E402
from prepare_hdf5 import prepare_file, sha256  # noqa: E402


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("small", "medium", "large"), required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--metric", choices=("l2", "ip"), required=True)
    parser.add_argument("--distribution", choices=("random", "correlated"), default="random")
    parser.add_argument("--selectivity", type=float, default=0.1)
    parser.add_argument("--nlist", type=int, default=128)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("PABP_DATA_DIR", Path(__file__).resolve().parents[2] / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get("PABP_RESULTS_DIR", Path(__file__).resolve().parents[1] / "results")))
    parser.add_argument("--source-url", help="Provenance URL for an existing local HDF5 source")
    parser.add_argument("--source-hdf5", type=Path, help="Existing local HDF5 source to prepare when arrays are absent")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    profiles = json.loads((Path(__file__).resolve().parents[1] / "configs" / "profiles.json").read_text())
    if args.dataset not in profiles[args.profile]:
        raise ValueError(f"Unknown dataset ID: {args.dataset}")
    count = profiles[args.profile][args.dataset]
    if not 0 <= args.selectivity <= 1 or args.queries < 1:
        raise ValueError("Selectivity must be in [0, 1] and queries must be positive")
    if not 1 <= args.nprobe <= args.nlist or args.candidate_budget < 1:
        raise ValueError("Require 1 <= nprobe <= nlist and a positive candidate budget")
    prepared = args.data_dir / args.dataset / "prepared"
    base_file, query_file = prepared / "base.npy", prepared / "queries.npy"
    if not base_file.exists() or not query_file.exists():
        if args.source_hdf5 and not args.source_url:
            raise ValueError("--source-url is required with --source-hdf5 for provenance")
        if not args.source_hdf5:
            raise FileNotFoundError(f"Prepared arrays missing at {prepared}; run scripts/prepare_small.py first")
        prepare_file(args.source_hdf5, prepared, args.dataset, count, args.queries, args.metric, args.source_url)
    base_all = np.load(base_file, mmap_mode="r", allow_pickle=False)
    queries_all = np.load(query_file, mmap_mode="r", allow_pickle=False)
    if base_all.dtype != np.float32 or queries_all.dtype != np.float32:
        raise ValueError("Prepared arrays must use float32")
    if len(base_all) < count:
        raise ValueError(f"Profile requires {count} vectors; only {len(base_all)} are available")
    if base_all.ndim != 2 or queries_all.ndim != 2 or base_all.shape[1] != queries_all.shape[1]:
        raise ValueError("Base and query arrays must be two-dimensional with matching dimensions")
    if len(queries_all) < args.queries:
        raise ValueError(f"Requested {args.queries} queries; only {len(queries_all)} are available")
    base = base_all[:count]
    queries = queries_all[:args.queries]
    faiss.omp_set_num_threads(1)
    started = time.perf_counter()
    index = build_ivf(base, args.nlist, args.metric, args.seed)
    build_seconds = time.perf_counter() - started
    lists = list_ids(index)
    base_sha256 = sha256(base_file)
    metadata_file = args.data_dir / args.dataset / "metadata" / args.profile / metadata_filename(args.distribution, args.selectivity, args.seed, base_sha256)
    if metadata_file.exists():
        labels = np.load(metadata_file, allow_pickle=False)
        if labels.dtype != np.bool_ or len(labels) != count or int(labels.sum()) != round(count * args.selectivity):
            raise ValueError(f"Metadata file does not match this run: {metadata_file}")
    else:
        labels = make_labels(base, args.selectivity, args.distribution, args.seed)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = metadata_file.with_suffix(".partial.npy")
        if temporary.exists():
            raise FileExistsError(f"Incomplete metadata file exists: {temporary}")
        np.save(temporary, labels)
        temporary.replace(metadata_file)
    eligible_ids = np.flatnonzero(labels).astype(np.int64)
    if len(eligible_ids) < 10:
        raise ValueError(f"Only {len(eligible_ids)} vectors satisfy the predicate; at least k=10 are required")
    bitmap, selector = bitmap_selector(labels)
    pabp_started = time.perf_counter()
    blocks = build_pabp(lists, labels, args.block_size)
    pabp_build_seconds = time.perf_counter() - pabp_started
    summary_count = sum(len(list_blocks) for list_blocks in blocks)
    python_block_bytes = sys.getsizeof(blocks) + sum(
        sys.getsizeof(list_blocks) + sum(sys.getsizeof(block) + sys.getsizeof(block[0]) for block in list_blocks)
        for list_blocks in blocks
    )
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.results_dir / args.profile / args.dataset / run_id
    if output.exists():
        raise FileExistsError(f"Result directory already exists: {output}")
    output.mkdir(parents=True)
    common = dict(profile=args.profile, dataset=args.dataset, vector_count=count,
                  distribution=args.distribution, selectivity=args.selectivity,
                  nlist=args.nlist, nprobe=args.nprobe, block_size=args.block_size,
                  candidate_budget=args.candidate_budget, run_id=run_id)
    columns = list(common) + ["method", "query_id", "recall_at_10", "completeness",
                               "latency_ms", "ids_examined", "blocks_skipped", "returned_ids"]
    rows = []
    for query_id, query_source in enumerate(queries):
        query = np.ascontiguousarray(query_source)
        methods = (
            ("exact_prefilter", lambda: exact_prefilter(base, query, eligible_ids, 10, args.metric)),
            ("ivf_postfilter", lambda: ivf_postfilter(index, query, labels, 10, args.candidate_budget, args.nprobe)),
            ("faiss_bitmap", lambda: faiss_bitmap(index, query, selector, 10, args.nprobe, lists)),
            ("pabp", lambda: search_pabp(index, base, query, labels, blocks, 10, args.nprobe, args.metric)),
        )
        truth = None
        for method, search in methods:
            start = time.perf_counter_ns()
            result = search()
            latency_ms = (time.perf_counter_ns() - start) / 1e6
            if truth is None:
                truth = set(result.ids)
            denominator = min(10, len(eligible_ids))
            recall = len(truth.intersection(result.ids)) / denominator if denominator else 1.0
            completeness = len(result.ids) / denominator if denominator else 1.0
            rows.append({**common, "method": method, "query_id": query_id,
                         "recall_at_10": recall, "completeness": completeness,
                         "latency_ms": latency_ms, "ids_examined": result.ids_examined,
                         "blocks_skipped": result.blocks_skipped,
                         "returned_ids": json.dumps(result.ids)})
    with (output / "raw.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {**common, "metric": args.metric, "dimension": base.shape[1],
                "eligible_count": len(eligible_ids), "query_count": len(queries),
                "seed": args.seed, "threads": 1, "build_seconds": build_seconds,
                "pabp_build_seconds": pabp_build_seconds, "block_count": summary_count,
                "summary_bits_bytes_lower_bound": (summary_count + 7) // 8,
                "pabp_python_block_structure_bytes_estimate": python_block_bytes,
                "pabp_list_id_copy_bytes": sum(ids.nbytes for ids in lists),
                "bitmap_bytes": bitmap.nbytes,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform.startswith("linux") else 1),
                "base_file": str(base_file.resolve()), "query_file": str(query_file.resolve()),
                "base_sha256": base_sha256,
                "metadata_file": str(metadata_file.resolve()), "metadata_sha256": sha256(metadata_file),
                "python": sys.version.split()[0], "faiss": faiss.__version__,
                "numpy": np.__version__, "platform": platform.platform()}
    manifest_file = prepared / "manifest.json"
    if manifest_file.exists():
        metadata["dataset_manifest"] = json.loads(manifest_file.read_text())
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_outputs(summarize(rows), output)
    print(output)


if __name__ == "__main__":
    main()
