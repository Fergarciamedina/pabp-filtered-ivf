# FAISS bitmap code guide

Location: `src/03_faiss_bitmap/faiss_bitmap/` · [Research study](../../../research/03_faiss_bitmap/STUDY.md) · [Code catalog](../../CODE_CATALOG.md)

## `__init__.py`

Implements B3. `bitmap_selector` packs a row-aligned Boolean eligibility mask into bytes and creates a FAISS `IDSelectorBitmap`; the packed array must remain alive while FAISS uses the selector. `faiss_bitmap` searches the shared IVF index with that selector and the requested probe count. When list IDs are supplied, it also estimates how many IDs in the probed lists could be checked.

B3 filters inside the IVF scan. It provides the baseline for measuring whether PABP's block summaries can avoid additional row-level checks. The evaluator builds the bitmap once per predicate in [`benchmark_cases.py`](../../../research/05_comparison/benchmark_cases.py).
