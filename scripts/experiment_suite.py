"""Construct the parameter sweep and export completed measurements."""

from __future__ import annotations

import csv
import itertools
import json
import tempfile
from pathlib import Path

from summarize import SUMMARY_COLUMNS


def create_scenarios(config: dict) -> list[dict]:
    axes = ("nprobe", "block_size", "candidate_budget")
    values = [config[key] for key in ("nprobes", "block_sizes", "candidate_budgets")]
    anchor = config["anchor"]
    for axis, choices in zip(axes, values):
        if not choices or any(type(choice) is not int for choice in choices) or type(anchor[axis]) is not int or anchor[axis] not in choices:
            raise ValueError(f"The anchor value for {axis} must be in its configured sweep")
    if type(config["nlist"]) is not int:
        raise ValueError("nlist must be an integer")
    variants = [tuple(anchor[axis] for axis in axes)]
    for axis, choices in zip(axes, values):
        for choice in choices:
            variants.append(tuple(choice if name == axis else anchor[name] for name in axes))
    if not config["distributions"] or not config["selectivities"]:
        raise ValueError("At least one distribution and selectivity are required")
    scenarios = []
    for distribution, selectivity, variant in itertools.product(
            dict.fromkeys(config["distributions"]), dict.fromkeys(config["selectivities"]), dict.fromkeys(variants)):
        if distribution not in ("random", "correlated"):
            raise ValueError(f"Unknown metadata distribution: {distribution}")
        scenarios.append(dict(distribution=distribution, selectivity=selectivity, nlist=config["nlist"],
                              **dict(zip(axes, variant))))
    return scenarios


def export_suite(root: Path, plan: dict) -> None:
    """Collect completed scenario summaries and paired measurements without running search."""
    summary = []
    pairs = []
    case_fields = ("metric", "dimension", "eligible_count", "repetitions", "warmup_queries",
                   "build_seconds", "list_copy_seconds", "pabp_build_seconds", "bitmap_build_seconds",
                   "block_count",
                   "pabp_python_block_structure_bytes_estimate", "pabp_list_id_copy_bytes",
                   "bitmap_bytes", "peak_rss_bytes", "b3_b4_matching_id_sets", "b3_b4_comparisons",
                   "base_sha256", "queries_sha256", "metadata_sha256", "pabp_variant",
                   "faiss_serialized_bytes", "pabp_summary_bytes", "pabp_category_bytes",
                   "category_metadata_seconds", "b3_b4_equivalent_scores", "runtime_cpu",
                   "runtime_session", "runtime_platform", "base_hash_scope", "predicate_model")
    key_fields = ("dataset", "vector_count", "distribution", "selectivity", "nlist",
                  "nprobe", "block_size", "candidate_budget", "run_id")
    for case_manifest in sorted(root.glob("cases/*/*/*/run.json")):
        metadata = json.loads(case_manifest.read_text(encoding="utf-8"))
        case_link = case_manifest.parent.relative_to(root).as_posix()
        with case_manifest.with_name("summary.csv").open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        if len(records) != 4 or {row["method"] for row in records} != {
                "exact_prefilter", "ivf_postfilter", "faiss_bitmap", "pabp"}:
            raise ValueError(f"Invalid method summaries in {case_manifest.parent}")
        metadata.update(runtime_cpu=metadata.get("environment", {}).get("cpu"),
                        runtime_session=metadata.get("environment", {}).get("runtime_session"),
                        runtime_platform=metadata.get("environment", {}).get("platform"))
        summary.extend({**row, **{key: metadata.get(key, "") for key in case_fields}, "case": case_link}
                       for row in records)
        by_method = {row["method"]: row for row in records}
        b3, b4 = by_method["faiss_bitmap"], by_method["pabp"]
        b3_ids, b4_ids = float(b3["mean_ids_examined"]), float(b4["mean_ids_examined"])
        pairs.append({
            **{key: metadata[key] for key in key_fields}, "case": case_link,
            "p50_b3_ms": b3["p50_latency_ms"], "p50_b4_ms": b4["p50_latency_ms"],
            "p50_speedup_b3_over_b4": float(b3["p50_latency_ms"]) / float(b4["p50_latency_ms"]),
            "p95_speedup_b3_over_b4": float(b3["p95_latency_ms"]) / float(b4["p95_latency_ms"]),
            "mean_recall_b3": b3["mean_recall_at_10"], "mean_recall_b4": b4["mean_recall_at_10"],
            "recall_delta_b4_minus_b3": float(b4["mean_recall_at_10"]) - float(b3["mean_recall_at_10"]),
            "completeness_delta_b4_minus_b3": float(b4["mean_completeness"]) - float(b3["mean_completeness"]),
            "mean_ids_b3": b3_ids, "mean_ids_b4": b4_ids,
            "id_check_reduction_fraction": 1 - b4_ids / b3_ids if b3_ids else "",
            "block_skip_fraction": b4["block_skip_fraction"],
            "matching_id_set_fraction": metadata["b3_b4_matching_id_sets"] / metadata["b3_b4_comparisons"],
        })
    if not pairs:
        raise ValueError("No completed scenarios are available for export")
    for name, rows, fields in (
        ("suite_summary.csv", summary, SUMMARY_COLUMNS + case_fields + ("case",)),
        ("b3_b4_comparison.csv", pairs, tuple(pairs[0])),
    ):
        temporary = root / (name + ".partial")
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(root / name)

    anchor = plan["settings"]["anchor"]
    lines = [
        "# PABP experiment results", "",
        f"Completed scenarios **{len(pairs)} / {plan['case_count']}**. "
        f"The run contains **{len(summary)} method summaries**.", "",
        "See [suite summary](suite_summary.csv), [paired B3–B4 comparisons](b3_b4_comparison.csv), "
        "and [plan](plan.json). The comparison below uses the shared reference settings.", "",
        "| Dataset | N | Distribution | Selectivity | B3 recall | B4 recall | B3/B4 p50 | ID checks avoided | Blocks skipped |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in pairs:
        if all(row[key] == value for key, value in anchor.items()):
            reduction = row["id_check_reduction_fraction"]
            skipped = row["block_skip_fraction"]
            reduction_text = f"{reduction:.1%}" if reduction != "" else "—"
            skipped_text = f"{float(skipped):.1%}" if skipped != "" else "—"
            lines.append(
                f"| {row['dataset']} | {row['vector_count']:,} | {row['distribution']} | {row['selectivity']:.1%} "
                f"| {float(row['mean_recall_b3']):.4f} | {float(row['mean_recall_b4']):.4f} "
                f"| {row['p50_speedup_b3_over_b4']:.3f}× | {reduction_text} | {skipped_text} |"
            )
    temporary = root / "analysis.md.partial"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(root / "analysis.md")
