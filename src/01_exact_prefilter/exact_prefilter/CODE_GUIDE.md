# Exact pre-filter code guide

Location: `src/01_exact_prefilter/exact_prefilter/` · [Research study](../../../research/01_exact_prefilter/STUDY.md) · [Code catalog](../../CODE_CATALOG.md)

## `__init__.py`

Implements B1. It receives the base-vector matrix, query vector, eligible row IDs, result limit `k` and distance metric. It scores every eligible vector in bounded chunks, ranks the scores and returns a `SearchResult`. B1 does not need an IVF index. In the benchmark, its result is the exact filtered reference used to calculate recall and completeness for B2–B4.

The function reuses scoring and ranking primitives from [`pabp/ivf.py`](../../04_pabp/pabp/ivf.py). The shared evaluator calls it in [`benchmark_cases.py`](../../../research/05_comparison/benchmark_cases.py).
