"""Summarize measured per-query results into portable CSV and Markdown tables."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


GROUP_COLUMNS = (
    "profile",
    "dataset",
    "vector_count",
    "method",
    "distribution",
    "selectivity",
    "nlist",
    "nprobe",
    "block_size",
    "candidate_budget",
    "run_id",
)
VALUE_COLUMNS = ("recall_at_10", "completeness", "latency_ms", "ids_examined", "blocks_skipped")
SUMMARY_COLUMNS = GROUP_COLUMNS + (
    "queries",
    "timed_searches",
    "mean_recall_at_10",
    "mean_completeness",
    "p50_latency_ms",
    "p95_latency_ms",
    "qps_sequential",
    "mean_ids_examined",
    "mean_blocks_skipped",
    "block_skip_fraction",
)


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = set(GROUP_COLUMNS + VALUE_COLUMNS)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError("No measured query rows found")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str | int | float]]:
    groups: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[column] for column in GROUP_COLUMNS)].append(row)

    output: list[dict[str, str | int | float]] = []
    for key, group in sorted(groups.items()):
        values = {column: [float(row[column]) for row in group] for column in VALUE_COLUMNS}
        if any(not math.isfinite(value) for column in VALUE_COLUMNS for value in values[column]):
            raise ValueError(f"Non-finite measurement in group {key}")
        latency = values["latency_ms"]
        if any(value <= 0 for value in latency):
            raise ValueError(f"Non-positive latency in group {key}")
        record: dict[str, str | int | float] = dict(zip(GROUP_COLUMNS, key))
        record.update(
            queries=len({row["query_id"] for row in group}) if "query_id" in group[0] else len(group),
            timed_searches=len(group),
            mean_recall_at_10=sum(values["recall_at_10"]) / len(group),
            mean_completeness=sum(values["completeness"]) / len(group),
            p50_latency_ms=percentile(latency, 50),
            p95_latency_ms=percentile(latency, 95),
            qps_sequential=1000 * len(group) / sum(latency),
            mean_ids_examined=sum(values["ids_examined"]) / len(group),
            mean_blocks_skipped=sum(values["blocks_skipped"]) / len(group),
        )
        visited = sum(int(row.get("blocks_visited", 0) or 0) for row in group)
        record["block_skip_fraction"] = sum(values["blocks_skipped"]) / visited if visited else ""
        output.append(record)
    return output


def write_outputs(records: list[dict[str, str | int | float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    columns = ("profile", "dataset", "method", "selectivity", "queries", "timed_searches",
               "mean_recall_at_10", "mean_completeness", "p50_latency_ms", "p95_latency_ms",
               "qps_sequential", "mean_ids_examined", "block_skip_fraction")
    lines = ["# Measured search results", "", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for record in records:
        cells = [f"{record[column]:.4f}" if isinstance(record[column], float) else str(record[column]) for column in columns]
        lines.append("| " + " | ".join(cells) + " |")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Measured per-query CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(summarize(read_rows(args.input)), args.output_dir)


if __name__ == "__main__":
    main()
