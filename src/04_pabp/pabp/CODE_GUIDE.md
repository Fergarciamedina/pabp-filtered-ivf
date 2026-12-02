# PABP code guide

Location: `src/04_pabp/pabp/` · [PABP research study](../../../research/04_pabp/STUDY.md) · [API and usage](../../../research/04_pabp/docs/API_AND_USAGE.md) · [Code catalog](../../CODE_CATALOG.md)

| File | What it does | Used by |
|---|---|---|
| [`categorical_blocks.py`](categorical_blocks.py) | Encodes up to 64 categories as bits, builds one OR summary per consecutive IVF-list block, and checks summaries against allowed-category bits before scoring eligible rows. | PABP search and experiment runner. |
| [`index.py`](index.py) | Validates vectors, maps user category values to compact codes, builds IVF and block summaries, and exposes `PABPIndex` plus `QueryResult`. | Python applications and the command-line interface. |
| [`ivf.py`](ivf.py) | Builds the shared `IndexIVFFlat`, extracts row IDs in list order, calculates scores and returns deterministic top-k results. | B1–B4 and `PABPIndex`. |
| [`cli.py`](cli.py) | Reads Parquet, JSON Lines or NumPy vectors with CSV metadata, runs PABP queries and writes JSON Lines results. | Installed `pabp-query` command. |
| [`search.py`](search.py) | Re-exports method functions and shared IVF helpers; creates stable cache names for generated predicate arrays. | Research runner and compatibility callers. |
| [`__init__.py`](__init__.py) | Exposes the public `PABPIndex` and `QueryResult` types. | `from pabp import PABPIndex`. |

The three baselines are separate top-level packages under `src/`: [exact pre-filter](../../01_exact_prefilter/exact_prefilter/CODE_GUIDE.md), [IVF post-filter](../../02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md) and [FAISS bitmap](../../03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md). Their studies and PABP's study are cross-linked from the [research catalog](../../../research/RESEARCH_CATALOG.md).
