"""Aggregate the exhaustive KNN reference cost from a completed suite."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from metrics.core import percentile, sequential_qps


def summarize(suite: Path) -> list[dict]:
    plan = json.loads((suite / "plan.json").read_text(encoding="utf-8"))
    output = []
    for pair in csv.DictReader((suite / "b3_b4_comparison.csv").open(newline="", encoding="utf-8")):
        case = suite / pair["case"]
        manifest = json.loads((case / "run.json").read_text(encoding="utf-8"))
        measurements = list(csv.DictReader((case / "knn_reference.csv").open(newline="", encoding="utf-8")))
        latency = [float(row["latency_ms"]) for row in measurements]
        output.append({
            "dataset": manifest["dataset"],
            "vector_count": manifest["vector_count"],
            "distribution": manifest["distribution"],
            "selectivity": manifest["selectivity"],
            "queries": len(measurements),
            "mean_latency_ms": sum(latency) / len(latency),
            "p50_latency_ms": percentile(latency, 50),
            "p95_latency_ms": percentile(latency, 95),
            "qps_sequential": sequential_qps(len(latency), latency),
            "ids_examined_per_query": manifest["vector_count"],
            "reference_role": "ground_truth_only_not_a_competing_method",
        })
    if len(output) != plan["case_count"]:
        raise ValueError("KNN reference rows do not match the completed campaign case count")
    return sorted(output, key=lambda row: (row["dataset"], row["vector_count"], row["distribution"], row["selectivity"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.suite)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summarized {len(rows)} KNN reference scenarios to {args.output}")


if __name__ == "__main__":
    main()
