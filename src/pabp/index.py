"""Build and query a reusable PABP index over user-supplied arrays."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .categorical_blocks import build_categorical_blocks, search_categorical
from .search import _scores, build_ivf, list_ids


@dataclass
class QueryResult:
    ids: list[int]
    scores: list[float]
    ids_examined: int
    blocks_skipped: int


def vector_matrix(vectors, *, name: str, single_query: bool = False) -> np.ndarray:
    """Validate real finite vectors and accept a single 1-D query if requested."""
    matrix = np.asarray(vectors)
    if single_query and matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or not all(matrix.shape) or matrix.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain a nonempty matrix of real numeric vectors")
    with np.errstate(over="ignore"):
        matrix = np.asarray(matrix, dtype=np.float32, order="C")
    for start in range(0, len(matrix), 4096):
        if not np.isfinite(matrix[start:start + 4096]).all():
            raise ValueError(f"{name} must contain finite float32 values")
    return matrix


class PABPIndex:
    """Index one categorical column. Keep the supplied vector array fixed after building."""

    def __init__(self, vectors, categories, *, nlist: int | None = None, block_size: int = 64,
                 metric: str = "l2", seed: int = 42):
        self._base = vector_matrix(vectors, name="Base")
        column = np.asarray(categories)
        if column.shape != (len(self._base),) or column.dtype.kind not in "iuU":
            raise ValueError("Provide one integer or text category per base vector")
        if column.dtype.kind == "U" and np.any(column == ""):
            raise ValueError("Category values must be nonempty")
        labels, codes = np.unique(column, return_inverse=True)
        if len(labels) > 64:
            raise ValueError("PABP supports up to 64 distinct categories in one column")
        if block_size < 1:
            raise ValueError("Block size must be positive")

        self._category_codes = dict(zip(labels.tolist(), range(len(labels))))
        self._categories = codes.astype(np.uint8)
        self._metric = metric
        if nlist is None:
            nlist = min(128, max(1, len(self._base) // 40))
        self._ivf = build_ivf(self._base, nlist, metric, seed)
        self._blocks = build_categorical_blocks(list_ids(self._ivf), self._categories, block_size)

    def search(self, queries, allowed_categories: Iterable[int | str], *, k: int = 10,
               nprobe: int | None = None) -> list[QueryResult]:
        """Return one result per query. IDs are zero-based rows and scores match the index metric."""
        queries = vector_matrix(queries, name="Queries", single_query=True)
        if queries.shape[1] != self._base.shape[1]:
            raise ValueError("Query dimension must match the indexed vectors")
        if nprobe is None:
            nprobe = min(8, self._ivf.nlist)
        if k < 1 or not 1 <= nprobe <= self._ivf.nlist:
            raise ValueError("Require k >= 1 and 1 <= nprobe <= nlist")
        if isinstance(allowed_categories, str):
            allowed_categories = [allowed_categories]
        allowed = 0
        for label in allowed_categories:
            code = self._category_codes.get(label)
            if code is not None:
                allowed |= 1 << code

        results = []
        for query in queries:
            hits = search_categorical(self._ivf, self._base, query, self._categories,
                                      self._blocks, allowed, k, nprobe, self._metric)
            scores = _scores(self._base, np.asarray(hits.ids, dtype=np.intp), query, self._metric)
            results.append(QueryResult(hits.ids, scores.tolist(), hits.ids_examined, hits.blocks_skipped))
        return results
