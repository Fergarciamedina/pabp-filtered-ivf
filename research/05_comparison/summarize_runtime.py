"""Summarize recorded method, KNN and setup timings for one completed suite."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(suite: Path) -> dict:
    manifests = list(suite.glob("cases/**/run.json"))
    if not manifests:
        raise FileNotFoundError(f"No case manifests found in {suite}")
    plan_path, progress_path = suite / "plan.json", suite / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
    if progress.get("started_at_utc") and progress.get("completed_at_utc"):
        started = datetime.fromisoformat(progress["started_at_utc"]).timestamp()
        completed = datetime.fromisoformat(progress["completed_at_utc"]).timestamp()
        timing_basis = "Run start/completion timestamps written by the runner."
    else:
        started = completed = None
        timing_basis = "No reliable run wall-time timer was recorded; wall duration is omitted."
    method = defaultdict(list)
    unique_knn = []
    setup = {name: {} for name in ("ivf_build", "ivf_list_copy", "pabp_build", "bitmap_build", "category_metadata")}
    host = None

    for manifest_path in manifests:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        host = meta["environment"]
        case = manifest_path.parent
        for row in read_csv(case / "raw.csv"):
            method[row["method"]].append(float(row["latency_ms"]))

        shared_key = (meta["dataset"], int(meta["vector_count"]), meta["distribution"])
        for name, field in (("ivf_build", "build_seconds"),
                            ("ivf_list_copy", "list_copy_seconds"),
                            ("pabp_build", "pabp_build_seconds"),
                            ("category_metadata", "category_metadata_seconds")):
            setup[name].setdefault(shared_key, float(meta[field]))
        mask_key = (*shared_key, float(meta["selectivity"]))
        setup["bitmap_build"].setdefault(mask_key, float(meta["bitmap_build_seconds"]))

        # The full-base scores are reused across all selectivities. Keep one
        # representative mask per dataset, N and distribution to avoid counting
        # the same scan four times.
        if float(meta["selectivity"]) == 0.5:
            unique_knn.extend(float(row["latency_ms"])
                              for row in read_csv(case / "knn_reference.csv"))

    method_totals = {
        name: {"calls": len(values), "total_seconds": sum(values) / 1000,
               "mean_latency_ms": sum(values) / len(values)}
        for name, values in sorted(method.items())
    }
    setup_totals = {
        name: {"instances": len(values), "total_seconds": sum(values.values())}
        for name, values in setup.items()
    }
    knn_seconds = sum(unique_knn) / 1000
    measured = knn_seconds + sum(x["total_seconds"] for x in method_totals.values()) \
        + sum(x["total_seconds"] for x in setup_totals.values())
    wall_seconds = completed - started if started is not None else None
    result = {
        "case_count": len(manifests),
        "unique_knn_reference_queries": len(unique_knn),
        "unique_knn_reference_total_seconds": knn_seconds,
        "method_query_timings": method_totals,
        "deduplicated_setup_timings": setup_totals,
        "sum_of_recorded_phase_times_seconds": measured,
        "runner_phase_seconds": progress.get("phase_seconds", {}),
        "environment_from_case_manifest": host,
        "phase_timing_limit": "Dataset conversion, source hashing, synthetic metadata-score generation, float64 spot checks, warmups, search-loop overhead and CSV/export time were not separately timed in this campaign. The exhaustive KNN full-base score scan was timed separately.",
    }
    if wall_seconds is not None:
        result["timing_basis"] = timing_basis
        result["elapsed_wall_seconds"] = wall_seconds
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.suite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote runtime summary to {args.output}")


if __name__ == "__main__":
    main()
