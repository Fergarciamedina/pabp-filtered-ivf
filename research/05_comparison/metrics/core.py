"""Shared scalar metrics used during search recording and aggregation."""

import math


def recall_at_k(truth_ids, returned_ids, target: int) -> float:
    if target <= 0:
        return 1.0
    return len(set(truth_ids).intersection(returned_ids)) / target


def completeness(returned_count: int, target: int) -> float:
    if target <= 0:
        return 1.0
    return returned_count / target


def percentile(values: list[float], percentage: float) -> float:
    if not values or not 0 <= percentage <= 100:
        raise ValueError("percentile requires values and a percentage in [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def sequential_qps(timed_searches: int, latency_ms: list[float]) -> float:
    total_ms = sum(latency_ms)
    if timed_searches < 1 or total_ms <= 0:
        raise ValueError("QPS requires positive search count and elapsed time")
    return 1000 * timed_searches / total_ms
