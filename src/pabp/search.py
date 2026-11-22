"""Filtered IVF baselines and conservative predicate-aware block pruning."""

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


def make_labels(base: np.ndarray, selectivity: float, distribution: str, seed: int) -> np.ndarray:
    if not 0 <= selectivity <= 1:
        raise ValueError("selectivity must be between zero and one")
    count = len(base)
    eligible_count = round(count * selectivity)
    labels = np.zeros(count, dtype=np.bool_)
    if distribution == "random":
        chosen = np.random.default_rng(seed).choice(count, eligible_count, replace=False)
    elif distribution == "correlated":
        # A fixed projection ties labels to vector space without depending on the IVF configuration.
        direction = np.random.default_rng(seed).standard_normal(base.shape[1]).astype(np.float32)
        direction /= np.linalg.norm(direction)
        projections = np.empty(count, dtype=np.float32)
        for start in range(0, count, 8192):
            end = min(start + 8192, count)
            projections[start:end] = base[start:end] @ direction
        chosen = np.lexsort((np.arange(count), projections))[:eligible_count]
    else:
        raise ValueError("distribution must be 'random' or 'correlated'")
    labels[chosen] = True
    return labels


def metadata_filename(distribution: str, selectivity: float, seed: int, base_sha256: str) -> str:
    basis_points = round(selectivity * 10000)
    if abs(selectivity - basis_points / 10000) > 1e-12:
        raise ValueError("Selectivity must be a whole number of basis points")
    return f"{distribution}_s{basis_points:04d}bp_seed{seed}_base{base_sha256[:12]}.npy"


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


def exact_prefilter(base: np.ndarray, query: np.ndarray, eligible_ids: np.ndarray, k: int, metric: str) -> SearchResult:
    # Bound temporary distance-array memory independently of dataset size.
    chunk = max(128, min(8192, 4_000_000 // base.shape[1]))
    score_parts = []
    for start in range(0, len(eligible_ids), chunk):
        score_parts.append(_scores(base, eligible_ids[start : start + chunk], query, metric))
    scores = np.concatenate(score_parts) if score_parts else np.empty(0, dtype=np.float32)
    return SearchResult(_topk(eligible_ids, scores, k, metric), len(eligible_ids))


def ivf_postfilter(index: faiss.IndexIVFFlat, query: np.ndarray, labels: np.ndarray, k: int, budget: int, nprobe: int) -> SearchResult:
    index.nprobe = nprobe
    _, candidates = index.search(query[None], budget)
    valid = [int(vector_id) for vector_id in candidates[0] if vector_id >= 0 and labels[vector_id]]
    return SearchResult(valid[:k], int(np.count_nonzero(candidates[0] >= 0)))


def faiss_bitmap(index: faiss.IndexIVFFlat, query: np.ndarray, selector: faiss.IDSelectorBitmap, k: int,
                 nprobe: int, lists: list[np.ndarray] | None = None) -> SearchResult:
    parameters = faiss.SearchParametersIVF(nprobe=nprobe, sel=selector)
    _, found = index.search(query[None], k, params=parameters)
    examined = 0
    if lists is not None:
        _, probed = index.quantizer.search(query[None], nprobe)
        examined = sum(len(lists[list_id]) for list_id in probed[0] if list_id >= 0)
    return SearchResult([int(vector_id) for vector_id in found[0] if vector_id >= 0], examined)


def build_pabp(lists: list[np.ndarray], labels: np.ndarray, block_size: int) -> list[list[tuple[np.ndarray, bool]]]:
    if block_size < 1:
        raise ValueError("block_size must be positive")
    return [[(ids[start : start + block_size], bool(labels[ids[start : start + block_size]].any()))
             for start in range(0, len(ids), block_size)] for ids in lists]


def search_pabp(index: faiss.IndexIVFFlat, base: np.ndarray, query: np.ndarray, labels: np.ndarray,
                blocks: list[list[tuple[np.ndarray, bool]]], k: int, nprobe: int, metric: str) -> SearchResult:
    _, probed = index.quantizer.search(query[None], nprobe)
    ids_parts = []
    examined = skipped = 0
    for list_id in probed[0]:
        if list_id < 0:
            continue
        for ids, may_match in blocks[list_id]:
            if not may_match:
                skipped += 1
                continue
            examined += len(ids)
            eligible = ids[labels[ids]]
            if len(eligible):
                ids_parts.append(eligible)
    ids = np.concatenate(ids_parts) if ids_parts else np.empty(0, dtype=np.int64)
    score_parts = []
    chunk = max(128, min(8192, 4_000_000 // base.shape[1]))
    for start in range(0, len(ids), chunk):
        score_parts.append(_scores(base, ids[start : start + chunk], query, metric))
    scores = np.concatenate(score_parts) if score_parts else np.empty(0, dtype=np.float32)
    return SearchResult(_topk(ids, scores, k, metric), examined, skipped)


def bitmap_selector(labels: np.ndarray) -> tuple[np.ndarray, faiss.IDSelectorBitmap]:
    bitmap = np.packbits(labels, bitorder="little")
    return bitmap, faiss.IDSelectorBitmap(len(labels), faiss.swig_ptr(bitmap))
