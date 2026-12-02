"""Exact filtered search over the eligible row IDs."""

import numpy as np

from pabp.ivf import SearchResult, _scores, _topk


def exact_prefilter(base: np.ndarray, query: np.ndarray, eligible_ids: np.ndarray, k: int, metric: str) -> SearchResult:
    # Bound temporary distance-array memory independently of dataset size.
    chunk = max(128, min(8192, 4_000_000 // base.shape[1]))
    score_parts = []
    for start in range(0, len(eligible_ids), chunk):
        score_parts.append(_scores(base, eligible_ids[start : start + chunk], query, metric))
    scores = np.concatenate(score_parts) if score_parts else np.empty(0, dtype=np.float32)
    return SearchResult(_topk(eligible_ids, scores, k, metric), len(eligible_ids))
