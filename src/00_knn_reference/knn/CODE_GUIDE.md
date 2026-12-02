# KNN reference code guide

Location: `src/00_knn_reference/knn/` · [Research study](../../../research/00_knn_reference/STUDY.md) · [Code catalog](../../CODE_CATALOG.md)

## `__init__.py`

`exact_knn_reference` scores every row in the base matrix in bounded chunks, applies the eligibility mask after scoring each chunk, and returns the exact top-k among eligible IDs. `exact_knn_reference_from_scores` performs that final exact selection when a full-base score vector has already been computed. Both report the full base size `N` as `ids_examined` and share the project's distance and tie-breaking functions from [`pabp/ivf.py`](../../04_pabp/pabp/ivf.py).

The benchmark reuses full-base scores across selectivity masks for the same query, then records exact filtered IDs in `knn_reference.csv`. The KNN scan cost is summarized separately and is not included as a fifth competing method or in B1–B4 latency rankings. The [shared evaluator](../../../research/05_comparison/benchmark_cases.py) verifies B1 against the reference.
