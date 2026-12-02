# IVF post-filter code guide

Location: `src/02_ivf_postfilter/ivf_postfilter/` · [Research study](../../../research/02_ivf_postfilter/STUDY.md) · [Code catalog](../../CODE_CATALOG.md)

## `__init__.py`

Implements B2. It receives a shared FAISS IVF index, query, Boolean eligibility mask, result limit `k`, candidate budget and probe count. It searches the unfiltered IVF index for a bounded shortlist, removes invalid IDs, checks eligibility in rank order and returns the first eligible results. Because the candidate pool is bounded, B2 may return fewer than `k` results or miss eligible neighbors.

The benchmark uses the same IVF index and query workload as B3 and B4. Calls sharing that index run sequentially because this method sets `index.nprobe`. Scoring result types are shared in [`pabp/ivf.py`](../../04_pabp/pabp/ivf.py); orchestration is in [`benchmark_cases.py`](../../../research/05_comparison/benchmark_cases.py).
