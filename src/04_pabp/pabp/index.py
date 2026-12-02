"""Build and query a reusable PABP index over user-supplied arrays."""
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .categorical_blocks import build_categorical_blocks, search_categorical
from .ivf import _scores, build_ivf, list_ids


@dataclass
class QueryResult:
    ids: list[int]
    scores: list[float]
    ids_examined: int
    blocks_skipped: int
    external_ids: list[int | str] | None = None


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
                 metric: str = "l2", seed: int = 42, ids=None):
        self._base = vector_matrix(vectors, name="Base")
        self._external_ids = None
        if ids is not None:
            ids = [value.item() if isinstance(value, np.generic) else value for value in ids]
            if (len(ids) != len(self._base)
                    or any(type(value) not in (int, str) or value == "" for value in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Provide one unique, nonempty text or integer ID per base vector")
            self._external_ids = ids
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

    @classmethod
    def from_records(cls, records, *, vector_field: str, category_field: str,
                     id_field: str | None = None, **index_options):
        """Build from database rows or records with fields chosen by the caller."""
        vectors, categories = [], []
        ids = [] if id_field else None
        for number, record in enumerate(records):
            try:
                vectors.append(record[vector_field])
                categories.append(record[category_field])
                if ids is not None:
                    ids.append(record[id_field])
            except (KeyError, TypeError, IndexError) as exc:
                raise ValueError(f"Record {number} is missing one of the selected fields") from exc
        return cls(vectors, categories, ids=ids, **index_options)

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
            external_ids = None if self._external_ids is None else [self._external_ids[i] for i in hits.ids]
            results.append(QueryResult(hits.ids, scores.tolist(), hits.ids_examined, hits.blocks_skipped, external_ids))
        return results
