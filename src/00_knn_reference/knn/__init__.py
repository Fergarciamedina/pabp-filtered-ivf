"""Exhaustive full-base KNN scan used as an independent filtered reference."""

import numpy as np

from pabp.ivf import SearchResult, _scores, _topk


def exact_knn_reference(
    base: np.ndarray,
    query: np.ndarray,
    eligible: np.ndarray,
    k: int,
    metric: str,
    chunk_size: int = 8192,
) -> SearchResult:
    """Score every base vector, then retain eligible rows and return exact top-k.

    This is a full-base KNN scan followed by the metadata predicate. It returns
    exact filtered neighbors while counting every base row as examined.
    """
    if base.ndim != 2 or base.dtype != np.float32:
        raise ValueError("base must be a two-dimensional float32 matrix")
    if eligible.dtype != np.bool_ or eligible.shape != (len(base),):
        raise ValueError("eligible must be a row-aligned Boolean mask")
    if k < 1 or chunk_size < 1 or metric not in ("l2", "ip"):
        raise ValueError("k, chunk_size, or metric is invalid")

    eligible_ids = []
    eligible_scores = []
    for start in range(0, len(base), chunk_size):
        stop = min(start + chunk_size, len(base))
        ids = np.arange(start, stop, dtype=np.int64)
        scores = _scores(base, ids, query, metric)
        # Apply eligibility after scoring this complete vector chunk.
        keep = eligible[start:stop]
        if keep.any():
            eligible_ids.append(ids[keep])
            eligible_scores.append(scores[keep])

    if not eligible_ids:
        return SearchResult([], ids_examined=len(base))
    ids = np.concatenate(eligible_ids)
    scores = np.concatenate(eligible_scores)
    return SearchResult(_topk(ids, scores, k, metric), ids_examined=len(base))


def exact_knn_reference_from_scores(
    scores: np.ndarray,
    eligible: np.ndarray,
    k: int,
    metric: str,
) -> SearchResult:
    """Select the exact filtered top-k from scores computed for every base row."""
    if scores.ndim != 1 or scores.dtype.kind != "f":
        raise ValueError("scores must be a one-dimensional floating-point array")
    if eligible.dtype != np.bool_ or eligible.shape != scores.shape:
        raise ValueError("eligible must be a row-aligned Boolean mask")
    if k < 1 or metric not in ("l2", "ip"):
        raise ValueError("k or metric is invalid")
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return SearchResult([], ids_examined=len(scores))
    return SearchResult(
        _topk(ids, scores[ids], k, metric), ids_examined=len(scores)
    )
