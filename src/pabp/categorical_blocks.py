"""Reusable categorical-presence bitsets for dense IVF blocks."""
from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from .search import SearchResult, _scores, _topk


@dataclass(frozen=True)
class CategoricalBlocks:
    block_size: int
    list_ids: list[np.ndarray]
    presence: list[np.ndarray]

    @property
    def summary_bytes(self) -> int:
        return sum(bits.nbytes for bits in self.presence)


def build_categorical_blocks(
    lists: list[np.ndarray], categories: np.ndarray, block_size: int
) -> CategoricalBlocks:
    """Store one uint64 per block for category IDs in [0, 63]."""
    if block_size < 1:
        raise ValueError("Block size must be positive")
    if categories.ndim != 1 or categories.dtype.kind not in "iu" or (
        len(categories) and (int(categories.min()) < 0 or int(categories.max()) > 63)
    ):
        raise ValueError("Expected one integer category in [0, 63] per vector")
    presence = []
    for ids in lists:
        if not len(ids):
            presence.append(np.empty(0, dtype=np.uint64))
            continue
        one_hot = np.left_shift(np.uint64(1), categories[ids].astype(np.uint64))
        starts = np.arange(0, len(ids), block_size)
        presence.append(np.bitwise_or.reduceat(one_hot, starts))
    return CategoricalBlocks(block_size, lists, presence)


def category_lookup(allowed: int) -> np.ndarray:
    """Compile an equality or union of categories into a per-ID lookup."""
    if not 0 <= allowed < 2**64:
        raise ValueError("Expected a 64-bit category predicate")
    return np.asarray([(allowed >> category) & 1 for category in range(64)], dtype=np.bool_)


def search_categorical(
    index: faiss.IndexIVFFlat, base: np.ndarray, query: np.ndarray, categories: np.ndarray,
    blocks: CategoricalBlocks, allowed: int, k: int, nprobe: int, metric: str,
) -> SearchResult:
    lookup = category_lookup(allowed)
    _, probed = index.quantizer.search(query[None], nprobe)
    eligible_parts = []
    examined = skipped = 0
    for list_id in probed[0]:
        if list_id < 0:
            continue
        ids = blocks.list_ids[list_id]
        presence = blocks.presence[list_id]
        surviving = np.flatnonzero(presence & np.uint64(allowed))
        skipped += len(presence) - len(surviving)
        for block_id in surviving:
            start = int(block_id) * blocks.block_size
            block_ids = ids[start:start + blocks.block_size]
            examined += len(block_ids)
            eligible = block_ids[lookup[categories[block_ids]]]
            if len(eligible):
                eligible_parts.append(eligible)
    ids = np.concatenate(eligible_parts) if eligible_parts else np.empty(0, dtype=np.int64)
    chunk = max(128, min(8192, 4_000_000 // base.shape[1]))
    parts = [_scores(base, ids[start:start + chunk], query, metric)
             for start in range(0, len(ids), chunk)]
    scores = np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    return SearchResult(_topk(ids, scores, k, metric), examined, skipped)
