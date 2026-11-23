"""Run one filtered IVF scenario, or use --suite to run the experiment matrix."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pabp.search import (  # noqa: E402
    bitmap_selector, build_ivf, build_pabp, exact_prefilter, faiss_bitmap,
    ivf_postfilter, list_ids, metadata_filename, search_pabp,
)
from summarize import write_outputs, summarize  # noqa: E402
from prepare_hdf5 import prepare_file, sha256  # noqa: E402
from prepare_datasets import DIMENSIONS, METRICS, predicate_mask, prepared_path  # noqa: E402
from provenance import source_fingerprint  # noqa: E402


METHODS = ("exact_prefilter", "ivf_postfilter", "faiss_bitmap", "pabp")
K = 10


def profile_counts() -> dict:
    return json.loads((Path(__file__).resolve().parents[1] / "configs" / "profiles.json").read_text())


def add_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get(
        "PABP_DATA_DIR", Path(__file__).resolve().parents[1] / "data")))
    parser.add_argument("--results-dir", type=Path, default=Path(os.environ.get(
        "PABP_RESULTS_DIR", Path(__file__).resolve().parents[1] / "results")))


def load_workload(prepared: Path, dataset: str, count: int, query_count: int, metric: str) -> tuple:
    base_file, query_file = prepared / "base.npy", prepared / "queries.npy"
    if not base_file.is_file() or not query_file.is_file():
        raise FileNotFoundError(f"Prepared arrays missing at {prepared}")
    base = np.load(base_file, mmap_mode="r", allow_pickle=False)
    queries = np.load(query_file, mmap_mode="r", allow_pickle=False)
    for array in (base, queries):
        if array.dtype != np.float32 or array.ndim != 2 or array.shape[1] != DIMENSIONS[dataset]:
            raise ValueError(f"Expected float32 vectors with dimension {DIMENSIONS[dataset]} in {prepared}")
    if len(base) < count or len(queries) < query_count:
        raise ValueError(f"{prepared} has {len(base)} base rows and {len(queries)} queries. "
                         f"The requested run needs {count} and {query_count}.")
    metadata = {
        "base_sha256": sha256(base_file), "queries_sha256": sha256(query_file),
        "base_file": str(base_file.resolve()), "query_file": str(query_file.resolve()),
    }
    manifest_file = prepared / "manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (manifest.get("metric") != metric or manifest.get("base_count") != len(base)
                or manifest.get("query_count") != len(queries)):
            raise ValueError(f"Dataset manifest disagrees with the requested metric or array sizes: {prepared}")
        for key in ("base_sha256", "queries_sha256"):
            if manifest[key] != metadata[key]:
                raise ValueError(f"{key} does not match {manifest_file}")
        metadata["dataset_manifest"] = manifest
    return base[:count], queries[:query_count], metadata


def environment() -> dict:
    cpu = platform.processor()
    ram_bytes = None
    if sys.platform == "darwin":
        import subprocess
        for field in ("machdep.cpu.brand_string", "hw.memsize"):
            check = subprocess.run(["sysctl", "-n", field], capture_output=True, text=True)
            if check.returncode == 0:
                if field == "hw.memsize":
                    ram_bytes = int(check.stdout)
                else:
                    cpu = check.stdout.strip()
    elif sys.platform.startswith("linux"):
        entries = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((line.partition(":")[2].strip() for line in entries if line.startswith("model name")), cpu)
        meminfo = Path("/proc/meminfo").read_text().splitlines()
        ram_bytes = int(meminfo[0].split()[1]) * 1024
    return {
        "python": sys.version.split()[0], "faiss": faiss.__version__,
        "numpy": np.__version__, "platform": platform.platform(), "cpu": cpu,
        "logical_cpus": os.cpu_count(), "host_ram_bytes": ram_bytes, "faiss_threads": 1,
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "MKL_NUM_THREADS", "BLIS_NUM_THREADS")},
    }


def load_labels(base: np.ndarray, common: dict, args: argparse.Namespace, base_sha: str) -> tuple:
    file = (args.data_dir / common["dataset"] / "metadata" / common["profile"] /
            metadata_filename(common["distribution"], common["selectivity"], args.seed, base_sha))
    labels = predicate_mask(base, file, common["selectivity"], common["distribution"], args.seed)
    return labels, {"metadata_file": str(file.resolve()), "metadata_sha256": sha256(file)}


def build_shared_index(base, nlist, metric, seed):
    faiss.omp_set_num_threads(1)
    started = time.perf_counter()
    index = build_ivf(base, nlist, metric, seed)
    elapsed = time.perf_counter() - started
    started = time.perf_counter()
    lists = list_ids(index)
    return index, lists, {"build_seconds": elapsed, "list_copy_seconds": time.perf_counter() - started,
                          "pabp_list_id_copy_bytes": sum(ids.nbytes for ids in lists)}


def time_search(search, query):
    started = time.perf_counter_ns()
    result = search(query)
    return result, max(1, time.perf_counter_ns() - started) / 1e6


def exact_samples(base, queries, eligible, metric, repetitions, warmup):
    def search(query):
        return exact_prefilter(base, query, eligible, K, metric)

    for query in queries[:warmup]:
        search(query)
    return [[time_search(search, query) for query in queries] for _ in range(repetitions)]


def prepare_blocks(lists, labels, block_size):
    started = time.perf_counter()
    blocks = build_pabp(lists, labels, block_size)
    elapsed = time.perf_counter() - started
    count = sum(len(group) for group in blocks)
    size = sys.getsizeof(blocks) + sum(
        sys.getsizeof(group) + sum(sys.getsizeof(block) + sys.getsizeof(block[0]) for block in group)
        for group in blocks
    )
    return blocks, {
        "pabp_build_seconds": elapsed, "block_count": count,
        "summary_bits_bytes_lower_bound": (count + 7) // 8,
        "pabp_python_block_structure_bytes_estimate": size,
    }


def collect_case(base, queries, metric, index, lists, labels, blocks, selector,
                 exact, common, warmup, selected):
    nprobe, budget = common["nprobe"], common["candidate_budget"]
    methods = (
        lambda q: ivf_postfilter(index, q, labels, K, budget, nprobe),
        lambda q: faiss_bitmap(index, q, selector, K, nprobe),
        lambda q: search_pabp(index, base, q, labels, blocks, K, nprobe, metric),
    )
    for query in queries[:warmup]:
        for name, search in zip(METHODS[1:], methods):
            if name in selected:
                search(query)
    rows = []
    agreement_count = 0
    eligible_k = min(K, int(labels.sum()))
    for repetition, samples in enumerate(exact):
        for query_id, (query, sample) in enumerate(zip(queries, samples)):
            offset = (repetition + query_id) % len(methods)
            measured = [sample, None, None, None]
            for step in range(len(methods)):
                j = (step + offset) % len(methods)
                if METHODS[j + 1] in selected:
                    measured[j + 1] = time_search(methods[j], query)
            # Work estimates use the selected lists outside the timed calls.
            _, probed = index.quantizer.search(query[None], nprobe)
            selected_lists = [list_id for list_id in probed[0] if list_id >= 0]
            bitmap_ids = sum(len(lists[list_id]) for list_id in selected_lists)
            visited = sum(len(blocks[list_id]) for list_id in selected_lists)
            truth = set(sample[0].ids)
            if len(truth) != eligible_k:
                raise ValueError("Exact filtered search returned an incorrect number of IDs")
            if measured[2] is not None and measured[3] is not None:
                agreement_count += set(measured[2][0].ids) == set(measured[3][0].ids)
            if measured[3] is not None and (measured[3][0].ids_examined > bitmap_ids or measured[3][0].blocks_skipped > visited):
                raise ValueError("PABP work counters exceed the probed search space")
            for method, measurement in zip(METHODS, measured):
                if method not in selected or measurement is None:
                    continue
                result, latency = measurement
                ids = result.ids
                if len(set(ids)) != len(ids) or len(ids) > eligible_k or any(
                    vector_id < 0 or vector_id >= len(labels) or not labels[vector_id] for vector_id in ids
                ):
                    raise ValueError(f"{method} returned an invalid or ineligible result")
                rows.append({
                    **common, "method": method, "query_id": query_id, "repetition": repetition,
                    "recall_at_10": len(truth.intersection(ids)) / eligible_k if eligible_k else 1.0,
                    "completeness": len(ids) / eligible_k if eligible_k else 1.0,
                    "latency_ms": latency, "ids_examined": bitmap_ids if method == "faiss_bitmap" else result.ids_examined,
                    "blocks_skipped": result.blocks_skipped,
                    "blocks_visited": visited if method == "pabp" else 0,
                    "returned_ids": json.dumps(ids),
                })
    return rows, agreement_count


def write_case(output: Path, rows: list[dict], metadata: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".writing-", dir=output.parent) as temporary:
        stage = Path(temporary) / "case"
        stage.mkdir()
        with (stage / "raw.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_outputs(summarize(rows), stage)
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def execute_cases(args, profile, dataset, scenarios, output_root, run_id, host, resume=False):
    count = profile_counts()[profile][dataset]
    metric = METRICS[dataset]
    prepared = prepared_path(args.data_dir, dataset, profile)
    base, queries, data_info = load_workload(prepared, dataset, count, args.queries, metric)
    pending = defaultdict(list)
    resume_masks = {}
    code_sha = source_fingerprint()
    for config in scenarios:
        case_id = (f"s{round(config['selectivity'] * 10000):04d}-{config['distribution']}"
                   f"-l{config['nlist']}-p{config['nprobe']}-b{config['block_size']}-c{config['candidate_budget']}")
        output = output_root / case_id if args.suite else output_root
        common = dict(profile=profile, dataset=dataset, vector_count=count, **config, run_id=run_id)
        if output.exists():
            if not resume or not all((output / name).is_file() for name in
                                     ("raw.csv", "run.json", "summary.csv", "summary.md")):
                raise FileExistsError(f"Output directory already exists or is incomplete: {output}")
            saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
            expected = {**common, **data_info, "environment": host, "seed": args.seed,
                        "repetitions": args.repetitions, "warmup_queries": args.warmup,
                        "query_count": len(queries), "code_sha256": code_sha}
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Cannot resume because configuration, inputs or environment changed: {output}")
            mask_file = Path(saved["metadata_file"])
            if mask_file not in resume_masks:
                resume_masks[mask_file] = sha256(mask_file)
            if resume_masks[mask_file] != saved["metadata_sha256"]:
                raise ValueError(f"Cannot resume with a changed eligibility mask: {mask_file}")
            continue
        key = (config["nlist"], config["distribution"], config["selectivity"])
        pending[key].append((config["block_size"], output, common))

    for nlist in sorted({key[0] for key in pending}):
        index, lists, index_info = build_shared_index(base, nlist, metric, args.seed)
        for key, cases in pending.items():
            if key[0] != nlist:
                continue
            labels, mask_info = load_labels(base, cases[0][2], args, data_info["base_sha256"])
            eligible = np.flatnonzero(labels)
            bitmap_started = time.perf_counter()
            bitmap, selector = bitmap_selector(labels)
            bitmap_seconds = time.perf_counter() - bitmap_started
            exact = exact_samples(base, queries, eligible, metric, args.repetitions, args.warmup)
            for block_size in sorted({case[0] for case in cases}):
                blocks, block_info = prepare_blocks(lists, labels, block_size)
                for size, output, common in cases:
                    if size != block_size:
                        continue
                    selected = getattr(args, "methods", METHODS)
                    rows, agreement = collect_case(base, queries, metric, index, lists, labels, blocks,
                                                   selector, exact, common, args.warmup, selected)
                    metadata = {
                        **common, **data_info, **mask_info, **index_info, **block_info,
                        "schema_version": 2, "code_sha256": code_sha, "metric": metric,
                        "dimension": base.shape[1],
                        "eligible_count": len(eligible), "query_count": len(queries),
                        "seed": args.seed, "repetitions": args.repetitions,
                        "warmup_queries": args.warmup, "environment": host,
                        "bitmap_bytes": bitmap.nbytes, "bitmap_build_seconds": bitmap_seconds,
                        "b3_b4_matching_id_sets": agreement,
                        "b3_b4_comparisons": (len(queries) * args.repetitions
                                             if "faiss_bitmap" in selected and "pabp" in selected else 0),
                        "methods": list(selected),
                        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        * (1024 if sys.platform.startswith("linux") else 1),
                    }
                    write_case(output, rows, metadata)
                    print(output, flush=True)
                    del rows
                del blocks
            del exact, eligible, selector, bitmap, labels
        del index, lists


def validate_measurement_options(args):
    if args.queries < 1 or args.repetitions < 1 or not 0 <= args.warmup <= args.queries or args.seed < 0:
        raise ValueError("Require positive queries and repetitions, warmup in [0, queries], and a nonnegative seed")


def validate_scenario(config, count):
    selectivity = config["selectivity"]
    if not 0 <= selectivity <= 1 or abs(selectivity - round(selectivity * 10000) / 10000) > 1e-12:
        raise ValueError("Selectivity must be in [0, 1] and expressible in whole basis points")
    if not 1 <= config["nprobe"] <= config["nlist"] <= count:
        raise ValueError("Require 1 <= nprobe <= nlist <= vector count")
    if config["block_size"] < 1 or config["candidate_budget"] < 1:
        raise ValueError("Block size and candidate budget must be positive")


def checked_run_id(value):
    run_id = value or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not run_id or not run_id.isascii() or not all(c.isalnum() or c in "-_" for c in run_id):
        raise ValueError("Run ID may contain only ASCII letters, digits, underscores and hyphens")
    return run_id


def benchmark_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=profile_counts(), required=True)
    parser.add_argument("--dataset", choices=METRICS, required=True)
    parser.add_argument("--metric", choices=("l2", "ip"))
    parser.add_argument("--distribution", choices=("random", "correlated"), default="random")
    parser.add_argument("--selectivity", type=float, default=0.1)
    parser.add_argument("--nlist", type=int, default=128)
    parser.add_argument("--nprobe", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--run-id")
    parser.add_argument("--source-url")
    parser.add_argument("--source-hdf5", type=Path)
    add_paths(parser)
    args = parser.parse_args()
    args.suite = False
    validate_measurement_options(args)
    validate_scenario(vars(args), profile_counts()[args.profile][args.dataset])
    if args.metric and args.metric != METRICS[args.dataset]:
        raise ValueError(f"Dataset {args.dataset} requires metric {METRICS[args.dataset]}")
    run_id = checked_run_id(args.run_id)
    output = args.results_dir / args.profile / args.dataset / run_id
    if args.source_hdf5:
        if not args.source_url:
            raise ValueError("--source-url is required with --source-hdf5")
        prepared = prepared_path(args.data_dir, args.dataset, args.profile)
        if not prepared.exists():
            prepare_file(args.source_hdf5, prepared, args.dataset,
                         profile_counts()[args.profile][args.dataset], args.queries,
                         METRICS[args.dataset], args.source_url, DIMENSIONS[args.dataset])
    config = {key: getattr(args, key) for key in
              ("nlist", "distribution", "selectivity", "nprobe", "block_size", "candidate_budget")}
    execute_cases(args, args.profile, args.dataset, [config], output, run_id, environment())


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--suite":
        from run_suite import suite_main
        suite_main(sys.argv[2:])
    else:
        benchmark_main()


if __name__ == "__main__":
    main()
