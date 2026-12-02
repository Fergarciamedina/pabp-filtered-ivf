"""IVF search followed by a predicate check on the retrieved candidates."""

import faiss
import numpy as np

from pabp.ivf import SearchResult


def ivf_postfilter(index: faiss.IndexIVFFlat, query: np.ndarray, labels: np.ndarray, k: int, budget: int, nprobe: int) -> SearchResult:
    index.nprobe = nprobe
    _, candidates = index.search(query[None], budget)
    valid = [int(vector_id) for vector_id in candidates[0] if vector_id >= 0 and labels[vector_id]]
    return SearchResult(valid[:k], int(np.count_nonzero(candidates[0] >= 0)))
