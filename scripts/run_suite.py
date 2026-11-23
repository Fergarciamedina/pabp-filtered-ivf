"""Plan, prepare, run, and export the reproducible filtered IVF experiment."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

from prepare_datasets import METRICS, add_storage_options, prepare_dataset
from run_benchmark import (add_paths, checked_run_id, environment, execute_cases, load_labels,
                           load_workload, profile_counts, validate_measurement_options, validate_scenario)
from summarize import SUMMARY_COLUMNS
from provenance import source_fingerprint


def default_experiment() -> dict:
    return json.loads((Path(__file__).resolve().parents[1] / "configs" / "experiment.json").read_text())


def create_scenarios(config: dict, full: bool) -> list[dict]:
    axes = ("nprobe", "block_size", "candidate_budget")
    values = [config[key] for key in ("nprobes", "block_sizes", "candidate_budgets")]
    anchor = config["anchor"]
    for axis, choices in zip(axes, values):
        if not choices or any(type(choice) is not int for choice in choices) or type(anchor[axis]) is not int or anchor[axis] not in choices:
            raise ValueError(f"The anchor value for {axis} must be in its configured sweep")
    if type(config["nlist"]) is not int:
        raise ValueError("nlist must be an integer")
    if full:
        variants = list(itertools.product(*values))
    else:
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


def suite_plan(args, config: dict) -> dict:
    scenarios = create_scenarios(config, args.grid == "full")
    profiles = list(dict.fromkeys(args.profile))
    datasets = list(dict.fromkeys(args.dataset))
    workloads = []
    for profile, dataset in itertools.product(profiles, datasets):
        target = profile_counts()[profile][dataset]
        count = min(target, args.vector_limit) if args.vector_limit else target
        for scenario in scenarios:
            validate_scenario(scenario, count)
        workloads.append({"profile": profile, "dataset": dataset, "base_count": count,
                          "metric": METRICS[dataset], "cases": len(scenarios)})
    return {"schema_version": 3, "pabp_variant": args.pabp_variant, "grid": args.grid, "settings": config, "workloads": workloads,
            "scenarios": scenarios, "case_count": len(workloads) * len(scenarios),
            "code_sha256": source_fingerprint()}


def export_suite(root: Path, plan: dict) -> None:
    """Collect completed scenario summaries and paired measurements without running search."""
    summary = []
    pairs = []
    case_fields = ("metric", "dimension", "eligible_count", "repetitions", "warmup_queries",
                   "build_seconds", "list_copy_seconds", "pabp_build_seconds", "bitmap_build_seconds",
                   "block_count", "summary_bits_bytes_lower_bound",
                   "pabp_python_block_structure_bytes_estimate", "pabp_list_id_copy_bytes",
                   "bitmap_bytes", "peak_rss_bytes", "b3_b4_matching_id_sets", "b3_b4_comparisons",
                   "base_sha256", "queries_sha256", "metadata_sha256", "pabp_variant",
                   "faiss_serialized_bytes", "pabp_summary_bytes", "pabp_category_bytes",
                   "category_metadata_seconds", "b3_b4_equivalent_scores", "runtime_cpu",
                   "runtime_session", "runtime_platform", "base_hash_scope", "predicate_model")
    key_fields = ("profile", "dataset", "vector_count", "distribution", "selectivity", "nlist",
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


def suite_main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare and run the PABP experiment matrix")
    parser.add_argument("--stage", choices=("plan", "prepare", "run", "all", "export"), default="plan")
    parser.add_argument("--profile", nargs="+", choices=profile_counts(), default=["small"])
    parser.add_argument("--dataset", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--grid", choices=("anchored", "full"), default="anchored")
    parser.add_argument("--config", type=Path, help="JSON file with overrides to the default experiment")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vector-limit", type=int, help="Cap each selected workload at this number of base rows")
    parser.add_argument("--pabp-variant", choices=("categorical", "mask"), default="categorical")
    add_paths(parser)
    add_storage_options(parser)
    args = parser.parse_args(argv)
    args.suite = True
    if args.vector_limit is not None and args.vector_limit < 1:
        parser.error("--vector-limit must be positive")

    if (args.stage == "export" or args.resume) and not args.run_id:
        parser.error("--run-id is required for export or resume")
    run_id = checked_run_id(args.run_id)
    root = args.results_dir / "suites" / run_id
    plan_path = root / "plan.json"
    if args.stage == "export":
        export_suite(root, json.loads(plan_path.read_text(encoding="utf-8")))
        print(root / "analysis.md")
        return

    config = default_experiment()
    if args.config:
        overrides = json.loads(args.config.read_text(encoding="utf-8"))
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
        config.update(overrides)
    for key in ("queries", "repetitions", "warmup", "seed"):
        value = config[key]
        if type(value) is not int:
            raise ValueError(f"{key} must be an integer")
        setattr(args, key, value)
    validate_measurement_options(args)
    plan = suite_plan(args, config)
    if args.stage == "plan":
        print(json.dumps(plan, indent=2))
        return

    if args.stage in ("run", "all"):
        host = environment()
        if args.resume:
            saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))
            saved_plan.pop("environment", None)
            if saved_plan != plan:
                raise ValueError("The saved plan differs from the current code or settings")
        else:
            if root.exists():
                raise FileExistsError(f"Suite already exists: {root}")
            root.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".planning-", dir=root.parent) as temporary:
                stage = Path(temporary) / "suite"
                stage.mkdir()
                (stage / plan_path.name).write_text(json.dumps({**plan, "environment": host}, indent=2) + "\n", encoding="utf-8")
                stage.rename(root)

    for item in plan["workloads"]:
        profile, dataset, count = item["profile"], item["dataset"], item["base_count"]
        args.resolved_count = count
        if args.stage in ("prepare", "all"):
            prepared = prepare_dataset(dataset, profile, count, args.queries, args.data_dir, args.results_dir,
                                       args.min_free_gb, args.max_project_gb, args.max_transfer_gb,
                                       args.download_hdf5)
            if args.stage == "prepare":
                base, queries, info = load_workload(prepared, dataset, count, args.queries, item["metric"])
                for distribution, selectivity in dict.fromkeys(
                        (case["distribution"], case["selectivity"]) for case in plan["scenarios"]):
                    load_labels(base, dict(profile=profile, dataset=dataset, distribution=distribution,
                                           selectivity=selectivity), args, info["base_sha256"])
                del base, queries
        if args.stage in ("run", "all"):
            execute_cases(args, profile, dataset, plan["scenarios"],
                          root / "cases" / profile / dataset, run_id, host, args.resume)
    if args.stage in ("run", "all"):
        export_suite(root, plan)
        print(root / "analysis.md", flush=True)
