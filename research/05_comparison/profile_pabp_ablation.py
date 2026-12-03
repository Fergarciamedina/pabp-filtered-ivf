"""Measure the effect of disabling block skipping on the same PABP search path."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter_ns
from typing import TYPE_CHECKING

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import faiss
import h5py
import numpy as np

from benchmark_cases import categorical_metadata, environment, sha256
from pabp.categorical_blocks import CategoricalBlocks, build_categorical_blocks, category_lookup, search_categorical
from pabp.ivf import _scores, _topk, build_ivf, list_ids
from scalability_inputs import load_mask, prefix_checksums

if TYPE_CHECKING:
    from collections.abc import Callable


def profile_search(index, base, query, categories, blocks, allowed, nprobe):
    """Diagnostic copy of the L2 search path, with only coarse timing boundaries."""
    clock = perf_counter_ns
    start = clock()
    lookup = category_lookup(allowed)
    _, probed = index.quantizer.search(query[None], nprobe)
    routed = clock()
    eligible_parts = []
    examined = skipped = 0
    for list_id in probed[0]:
        if list_id < 0:
            continue
        ids = blocks.list_ids[list_id]
        presence = blocks.presence[list_id]
        surviving = np.flatnonzero(presence & np.uint64(allowed))
        skipped += len(presence) - len(surviving)
        for block_id in surviving:
            start_id = int(block_id) * blocks.block_size
            block_ids = ids[start_id:start_id + blocks.block_size]
            examined += len(block_ids)
            eligible = block_ids[lookup[categories[block_ids]]]
            if len(eligible):
                eligible_parts.append(eligible)
    ids = np.concatenate(eligible_parts) if eligible_parts else np.empty(0, dtype=np.int64)
    filtered = clock()
    chunk = max(128, min(8192, 4_000_000 // base.shape[1]))
    parts = [_scores(base, ids[i:i + chunk], query, "l2") for i in range(0, len(ids), chunk)]
    scores = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    scored = clock()
    ranked = _topk(ids, scores, 10, "l2")
    finished = clock()
    return (ranked, examined, skipped), np.diff([start, routed, filtered, scored, finished])


def measure(searches: tuple[Callable, Callable], queries, repetitions, warmups):
    rows = []
    for query in queries[:warmups]:
        for search in searches:
            search(query)
    for repetition in range(repetitions):
        for query_id, query in enumerate(queries):
            first = (repetition + query_id) % 2
            samples = {}
            for variant in (first, 1 - first):
                started = perf_counter_ns()
                result = searches[variant](query)
                samples[variant] = (result, perf_counter_ns() - started)
            pruned, pruned_ns = samples[0]
            all_blocks, all_blocks_ns = samples[1]
            if pruned.ids != all_blocks.ids or all_blocks.blocks_skipped != 0:
                raise ValueError("Control changed ranked IDs or skipped blocks")
            rows.append(dict(repetition=repetition, query_id=query_id,
                             pruned_ns=pruned_ns, no_skip_ns=all_blocks_ns,
                             pruned_rows=pruned.ids_examined, no_skip_rows=all_blocks.ids_examined,
                             blocks_skipped=pruned.blocks_skipped))
    return rows


def load_inputs(args):
    case_root = args.suite / "cases/n250000/sift_128"
    manifests = {
        layout: json.loads((case_root / f"s0100-{layout}-l128-p8-b64-c100/run.json").read_text())
        for layout in ("random", "correlated")
    }
    manifest = manifests["random"]
    with h5py.File(args.sift, "r") as hdf:
        base = np.asarray(hdf["train"][:manifest["vector_count"]], dtype=np.float32)
        queries = np.asarray(hdf["test"][:manifest["query_count"]], dtype=np.float32)
    base_hash = prefix_checksums(base, [len(base)])[len(base)]
    query_file = BytesIO()
    np.save(query_file, queries)
    query_hash = hashlib.sha256(query_file.getbuffer()).hexdigest()
    masks = args.suite / "predicates/sift_128/n250000"
    for layout, recorded in manifests.items():
        _, path = load_mask(masks, len(base), layout, recorded["selectivity"], recorded["seed"], base_hash)
        if (base_hash != recorded["base_sha256"] or query_hash != recorded["queries_sha256"]
                or sha256(path) != recorded["metadata_sha256"]):
            raise ValueError(f"Source arrays or {layout} eligibility mask differ from the recorded campaign")
    return base, queries, manifest, manifests, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sift", required=True, type=Path, help="Original SIFT HDF5 file")
    parser.add_argument("--suite", required=True, type=Path, help="Main campaign with manifests and saved masks")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(1)
    base, queries, manifest, manifests, masks = load_inputs(args)
    index = build_ivf(base, manifest["nlist"], "l2", manifest["seed"])
    lists = list_ids(index)
    nprobe = manifest["nprobe"]
    csv_rows = []
    summary = {}
    for layout in manifests:
        categories, predicates = categorical_metadata(len(base), masks, layout, manifest["joint_category_selectivities"],
                                                       manifest["seed"], manifest["base_sha256"])
        allowed = predicates[manifest["selectivity"]]
        lookup = category_lookup(allowed)
        eligibility, _ = load_mask(masks, len(base), layout, manifest["selectivity"], manifest["seed"], manifest["base_sha256"])
        if not np.array_equal(lookup[categories], eligibility):
            raise ValueError("The categorical predicate disagrees with the recorded eligibility mask")
        blocks = build_categorical_blocks(lists, categories, manifest["block_size"])
        # Every summary intersects the same nonempty filter. All remaining work is unchanged.
        unpruned = replace(blocks, presence=[np.full_like(words, allowed) for words in blocks.presence])

        def make_search(structure: CategoricalBlocks):
            return lambda query: search_categorical(
                index, base, query, categories, structure, allowed, 10, nprobe, "l2")

        searches = make_search(blocks), make_search(unpruned)
        rows = measure(searches, queries, manifest["repetitions"], manifest["warmup_queries"])
        eligible_in_probes = np.asarray([eligibility[ids].sum() for ids in lists])
        _, routes = index.quantizer.search(queries, nprobe)
        coverage = eligible_in_probes[routes].sum(axis=1)
        profile = []
        for query in queries:
            result, stages = profile_search(index, base, query, categories, blocks, allowed, nprobe)
            observed = searches[0](query)
            if result != (observed.ids, observed.ids_examined, observed.blocks_skipped):
                raise ValueError("Instrumented path disagrees with production search")
            profile.append(stages)
        profile = np.asarray(profile)
        for row in rows:
            row.update(distribution=layout, eligible_in_probes=int(coverage[row["query_id"]]))
        csv_rows.extend(rows)
        stage_names = ("route_and_lookup", "block_tests_and_filter", "scoring", "ranking")
        summary[layout] = {
            "matched_rankings": len(rows),
            "pruned_p50_ms": float(np.median([r["pruned_ns"] for r in rows]) / 1e6),
            "no_skip_p50_ms": float(np.median([r["no_skip_ns"] for r in rows]) / 1e6),
            "median_paired_speedup": float(np.median([r["no_skip_ns"] / r["pruned_ns"] for r in rows])),
            "mean_pruned_rows": float(np.mean([r["pruned_rows"] for r in rows])),
            "mean_no_skip_rows": float(np.mean([r["no_skip_rows"] for r in rows])),
            "median_eligible_in_probes": float(np.median(coverage)),
            "eligible_in_probes_iqr": np.percentile(coverage, [25, 75]).tolist(),
            "profile_stage_p50_ms": dict(zip(stage_names, (np.median(profile, axis=0) / 1e6).tolist())),
        }
        fields = ["distribution", "query_id", *stage_names]
        with (args.output / f"profile_{layout}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows([layout, i, *stages] for i, stages in enumerate(profile))
    with (args.output / "paired_queries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    provenance = {key: manifest[key] for key in (
        "dataset", "vector_count", "nlist", "nprobe", "block_size", "query_count", "repetitions",
        "warmup_queries", "selectivity", "seed", "base_sha256", "queries_sha256")}
    provenance["metadata_sha256"] = {layout: data["metadata_sha256"] for layout, data in manifests.items()}
    (args.output / "summary.json").write_text(json.dumps(
        {"settings": provenance, "environment": environment(), "results": summary}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
