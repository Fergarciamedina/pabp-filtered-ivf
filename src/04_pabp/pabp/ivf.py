"""Shared IVF construction, scoring and search output."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np


@dataclass
class SearchResult:
    ids: list[int]
    ids_examined: int
    blocks_skipped: int = 0


def build_ivf(base: np.ndarray, nlist: int, metric: str, seed: int = 42) -> faiss.IndexIVFFlat:
    if base.ndim != 2 or base.dtype != np.float32:
        raise ValueError("Base vectors must be a two-dimensional float32 array")
    if nlist < 1 or nlist > len(base):
        raise ValueError("nlist must be between 1 and the number of base vectors")
    if metric not in ("l2", "ip"):
        raise ValueError("metric must be 'l2' or 'ip'")
    dimension = base.shape[1]
    kind = faiss.METRIC_L2 if metric == "l2" else faiss.METRIC_INNER_PRODUCT
    quantizer = faiss.IndexFlatL2(dimension) if metric == "l2" else faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, kind)
    training_count = min(len(base), max(10000, 40 * nlist))
    training_ids = np.random.default_rng(seed).choice(len(base), training_count, replace=False)
    index.train(np.ascontiguousarray(base[training_ids]))
    for start in range(0, len(base), 32768):
        index.add(np.ascontiguousarray(base[start : start + 32768]))
    return index


def list_ids(index: faiss.IndexIVFFlat) -> list[np.ndarray]:
    lists = []
    for list_id in range(index.nlist):
        count = index.invlists.list_size(list_id)
        ids = faiss.rev_swig_ptr(index.invlists.get_ids(list_id), count).copy() if count else np.empty(0, dtype=np.int64)
        lists.append(ids)
    return lists


def _topk(ids: np.ndarray, scores: np.ndarray, k: int, metric: str) -> list[int]:
    if not len(ids):
        return []
    order = np.lexsort((ids, scores if metric == "l2" else -scores))[:k]
    return ids[order].astype(int).tolist()


def _scores(base: np.ndarray, ids: np.ndarray, query: np.ndarray, metric: str) -> np.ndarray:
    if metric == "l2":
        delta = base[ids] - query
        return np.einsum("ij,ij->i", delta, delta)
    return base[ids] @ query
