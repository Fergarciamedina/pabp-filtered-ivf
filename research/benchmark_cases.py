"""Build a shared IVF index and time the four methods for each scenario."""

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
from pabp.ivf import _scores, build_ivf, list_ids
from pabp.baselines.exact_prefilter import exact_prefilter
from pabp.baselines.faiss_bitmap import bitmap_selector, faiss_bitmap
from pabp.baselines.ivf_postfilter import ivf_postfilter
from pabp.categorical_blocks import build_categorical_blocks, category_lookup, search_categorical  # noqa: E402
from summarize import write_outputs, summarize  # noqa: E402
from prepare_hdf5 import sha256  # noqa: E402
from prepare_datasets import DIMENSIONS, METRICS
from scalability_inputs import load_mask  # noqa: E402
from provenance import source_fingerprint  # noqa: E402


METHODS = ("exact_prefilter", "ivf_postfilter", "faiss_bitmap", "pabp")
K = 10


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
        "runtime_session": os.environ.get("PABP_RUNTIME_SESSION"),
        "logical_cpus": os.cpu_count(), "host_ram_bytes": ram_bytes, "faiss_threads": 1,
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                                "MKL_NUM_THREADS", "BLIS_NUM_THREADS")},
    }


def build_shared_index(base, nlist, metric, seed):
    faiss.omp_set_num_threads(1)
    started = time.perf_counter()
    index = build_ivf(base, nlist, metric, seed)
    elapsed = time.perf_counter() - started
    started = time.perf_counter()
    lists = list_ids(index)
    copy_seconds = time.perf_counter() - started
    serialized_bytes = 0

    def count_bytes(chunk):
        nonlocal serialized_bytes
        serialized_bytes += len(chunk)
        return len(chunk)

    writer = faiss.PyCallbackIOWriter(count_bytes, 1024 * 1024)
    faiss.write_index(index, writer)
    return index, lists, {"build_seconds": elapsed, "list_copy_seconds": copy_seconds,
                          "faiss_serialized_bytes": serialized_bytes,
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


def collect_case(base, queries, metric, index, lists, labels, block_counts, selector,
                 exact, common, warmup, pabp_search):
    nprobe, budget = common["nprobe"], common["candidate_budget"]
    methods = (
        lambda q: ivf_postfilter(index, q, labels, K, budget, nprobe),
        lambda q: faiss_bitmap(index, q, selector, K, nprobe),
        pabp_search,
    )
    for query in queries[:warmup]:
        for search in methods:
            search(query)
    rows = []
    agreement_count = 0
    equivalent_count = 0
    eligible_k = min(K, int(labels.sum()))
    for repetition, samples in enumerate(exact):
        for query_id, (query, sample) in enumerate(zip(queries, samples)):
            offset = (repetition + query_id) % len(methods)
            measured = [sample, None, None, None]
            for step in range(len(methods)):
                j = (step + offset) % len(methods)
                measured[j + 1] = time_search(methods[j], query)
            # Work estimates use the selected lists outside the timed calls.
            _, probed = index.quantizer.search(query[None], nprobe)
            selected_lists = [list_id for list_id in probed[0] if list_id >= 0]
            bitmap_ids = sum(len(lists[list_id]) for list_id in selected_lists)
            visited = sum(block_counts[list_id] for list_id in selected_lists)
            truth = set(sample[0].ids)
            if len(truth) != eligible_k:
                raise ValueError("Exact filtered search returned an incorrect number of IDs")
            bitmap_ids_found, pabp_ids_found = measured[2][0].ids, measured[3][0].ids
            bitmap_set, pabp_set = set(bitmap_ids_found), set(pabp_ids_found)
            identical = bitmap_set == pabp_set
            agreement_count += identical
            if not identical:
                a, b = bitmap_set - pabp_set, pabp_set - bitmap_set
                if len(a) != len(b) or not np.allclose(
                    np.sort(_scores(base, np.asarray(sorted(a), dtype=np.int64), query, metric)),
                    np.sort(_scores(base, np.asarray(sorted(b), dtype=np.int64), query, metric)),
                    rtol=1e-5, atol=1e-6,
                ):
                    raise ValueError("FAISS bitmap and PABP returned different scores in the same probed lists")
            equivalent_count += 1
            if measured[3][0].ids_examined > bitmap_ids or measured[3][0].blocks_skipped > visited:
                raise ValueError("PABP work counters exceed the probed search space")
            for method, measurement in zip(METHODS, measured):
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
    return rows, agreement_count, equivalent_count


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


def categorical_metadata(count, predicate_dir, distribution, selectivities, seed, base_sha):
    """Encode joint membership in the existing synthetic predicates as one category."""
    selectivities = sorted(selectivities)
    if len(selectivities) > 6:
        raise ValueError("Joint categorical encoding supports up to six selectivities")
    categories = np.zeros(count, dtype=np.uint8)
    for bit, selectivity in enumerate(selectivities):
        mask, _ = load_mask(predicate_dir, count, distribution, selectivity, seed, base_sha)
        categories[mask] |= 1 << bit
    predicates = {selectivity: sum(1 << category for category in range(1 << len(selectivities))
                                   if category & (1 << bit))
                  for bit, selectivity in enumerate(selectivities)}
    return categories, predicates


def audit_exact(base, query, eligible, metric, observed):
    """Independently score one filtered query in float64, allowing cutoff ties."""
    values = np.empty(len(eligible), dtype=np.float64)
    q = query.astype(np.float64)
    for start in range(0, len(eligible), 1024):
        ids = eligible[start:start + 1024]
        x = base[ids].astype(np.float64)
        scores = np.sum((x - q) ** 2, axis=1) if metric == "l2" else -(x @ q)
        values[start:start + len(ids)] = scores
    expected = np.sort(values)[:K]
    ids = np.asarray(observed, dtype=np.int64)
    actual = np.sort(values[np.searchsorted(eligible, ids)])
    if len(expected) != len(actual) or not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
        raise ValueError("Independent float64 ground truth check failed")


def execute_cases(args, dataset, scenarios, output_root, predicate_dir, run_id, host, workload, *, metric=None):
    base, queries, data_info = workload
    count = len(base)
    if metric is None:
        metric = METRICS[dataset]
    prefix_sha = data_info["base_sha256"]
    pending = defaultdict(list)
    resume_masks = {}
    code_sha = source_fingerprint()
    for config in scenarios:
        case_id = (f"s{round(config['selectivity'] * 10000):04d}-{config['distribution']}"
                   f"-l{config['nlist']}-p{config['nprobe']}-b{config['block_size']}-c{config['candidate_budget']}")
        output = output_root / case_id
        common = dict(dataset=dataset, vector_count=count, **config, run_id=run_id)
        if output.exists():
            if not args.resume or not all((output / name).is_file() for name in
                                     ("raw.csv", "run.json", "summary.csv", "summary.md")):
                raise FileExistsError(f"Output directory already exists or is incomplete: {output}")
            saved = json.loads((output / "run.json").read_text(encoding="utf-8"))
            expected = {**common, "base_sha256": data_info["base_sha256"],
                        "queries_sha256": data_info["queries_sha256"], "seed": args.seed,
                        "repetitions": args.repetitions, "warmup_queries": args.warmup,
                        "query_count": len(queries), "code_sha256": code_sha}
            if any(saved.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Cannot resume because configuration, inputs or environment changed: {output}")
            predicate = (config["distribution"], config["selectivity"])
            if predicate not in resume_masks:
                _, mask_file = load_mask(predicate_dir, count, *predicate, args.seed, prefix_sha)
                resume_masks[predicate] = sha256(mask_file)
            if resume_masks[predicate] != saved["metadata_sha256"]:
                raise ValueError(f"Cannot resume with a changed eligibility mask: {output}")
            continue
        key = (config["nlist"], config["distribution"], config["selectivity"])
        pending[key].append((config["block_size"], output, common))

    for nlist in sorted({key[0] for key in pending}):
        index, lists, index_info = build_shared_index(base, nlist, metric, args.seed)
        distributions = sorted({key[1] for key in pending if key[0] == nlist})
        for distribution in distributions:
            groups = [cases for key, cases in pending.items() if key[:2] == (nlist, distribution)]
            cached_blocks = {}
            started = time.perf_counter()
            categories, allowed_by_selectivity = categorical_metadata(
                count, predicate_dir, distribution, {case["selectivity"] for case in scenarios},
                args.seed, prefix_sha)
            metadata_seconds = time.perf_counter() - started
            for size in sorted({case[0] for group in groups for case in group}):
                started = time.perf_counter()
                structure = build_categorical_blocks(lists, categories, size)
                elapsed = time.perf_counter() - started
                counts = [len(x) for x in structure.presence]
                wrapper_bytes = (sys.getsizeof(structure) + sys.getsizeof(vars(structure))
                                 + sys.getsizeof(structure.presence)
                                 + sum(sys.getsizeof(x) - x.nbytes for x in structure.presence))
                cached_blocks[size] = (structure, counts, {
                    "pabp_build_seconds": elapsed, "block_count": sum(counts),
                    "pabp_summary_bytes": structure.summary_bytes,
                    "pabp_category_bytes": categories.nbytes,
                    "pabp_python_block_structure_bytes_estimate": wrapper_bytes,
                    "category_metadata_seconds": metadata_seconds,
                })

            for cases in groups:
                common = cases[0][2]
                labels, mask_file = load_mask(predicate_dir, count, distribution,
                                              common["selectivity"], args.seed, prefix_sha)
                mask_info = {"metadata_file": str(mask_file), "metadata_sha256": sha256(mask_file)}
                eligible = np.flatnonzero(labels)
                allowed = allowed_by_selectivity[common["selectivity"]]
                if not np.array_equal(category_lookup(allowed)[categories], labels):
                    raise ValueError("Categorical predicate disagrees with the benchmark mask")
                bitmap_started = time.perf_counter()
                bitmap, selector = bitmap_selector(labels)
                bitmap_seconds = time.perf_counter() - bitmap_started
                exact = exact_samples(base, queries, eligible, metric, args.repetitions, args.warmup)
                audit_exact(base, queries[0], eligible, metric, exact[0][0][0].ids)
                for block_size in sorted({case[0] for case in cases}):
                    blocks, block_counts, block_info = cached_blocks[block_size]
                    for size, output, common in cases:
                        if size != block_size:
                            continue
                        nprobe = common["nprobe"]
                        def search(query):
                            return search_categorical(index, base, query, categories, blocks,
                                                      allowed, K, nprobe, metric)

                        rows, agreement, equivalent = collect_case(
                            base, queries, metric, index, lists, labels, block_counts, selector,
                            exact, common, args.warmup, search)
                        metadata = {
                            **common, **data_info, **mask_info, **index_info, **block_info,
                            "schema_version": 4, "code_sha256": code_sha, "metric": metric,
                            "pabp_variant": "categorical", "dimension": base.shape[1],
                            "eligible_count": len(eligible), "query_count": len(queries),
                            "seed": args.seed, "repetitions": args.repetitions,
                            "warmup_queries": args.warmup, "environment": host,
                            "bitmap_bytes": bitmap.nbytes, "bitmap_build_seconds": bitmap_seconds,
                            "b3_b4_matching_id_sets": agreement, "b3_b4_equivalent_scores": equivalent,
                            "b3_b4_comparisons": len(queries) * args.repetitions,
                            "methods": list(METHODS), "exact_float64_first_query_checked": True,
                            "allowed_category_bits": f"{allowed:016x}",
                            "joint_category_selectivities": sorted(allowed_by_selectivity),
                            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            * (1024 if sys.platform.startswith("linux") else 1),
                        }
                        write_case(output, rows, metadata)
                        print(output, flush=True)
                    del blocks
                del exact, eligible, selector, bitmap, labels
            del cached_blocks, categories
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
