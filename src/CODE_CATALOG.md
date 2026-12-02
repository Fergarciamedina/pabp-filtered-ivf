# Reusable code catalog

The numbered folders provide the same reading order as `research/`. Each contains the Python import package named in its path. Numeric prefixes are folder names only; imports remain stable (`knn`, `exact_prefilter`, `ivf_postfilter`, `faiss_bitmap`, `pabp`). Each package's `CODE_GUIDE.md` documents its Python files, purpose, inputs and outputs.

| Order | Code folder | Main files and role | Used by |
|---|---|---|---|
| 00 | [`00_knn_reference/knn/`](00_knn_reference/knn/) | `__init__.py`: scores the full base and returns exact top-k among rows eligible for the same predicate. | Independent exact filtered reference; not one of the four competitors. |
| 01 | [`01_exact_prefilter/exact_prefilter/`](01_exact_prefilter/exact_prefilter/) | `__init__.py`: scores every eligible base row in chunks. | B1 exact pre-filter. |
| 02 | [`02_ivf_postfilter/ivf_postfilter/`](02_ivf_postfilter/ivf_postfilter/) | `__init__.py`: searches a bounded IVF candidate pool, then applies eligibility. | B2 IVF post-filter. |
| 03 | [`03_faiss_bitmap/faiss_bitmap/`](03_faiss_bitmap/faiss_bitmap/) | `__init__.py`: packs eligibility and searches IVF with FAISS `IDSelectorBitmap`. | B3 FAISS bitmap. |
| 04 | [`04_pabp/pabp/`](04_pabp/pabp/) | `categorical_blocks.py`, `index.py`, `ivf.py`, `search.py`, `cli.py`, package API. | B4 PABP, shared IVF primitives, and public API. |

## Crosswalk to research

| Code | Scientific study |
|---|---|
| [00 KNN code guide](00_knn_reference/knn/CODE_GUIDE.md) | [00 KNN reference](../research/00_knn_reference/STUDY.md) |
| [01 exact pre-filter guide](01_exact_prefilter/exact_prefilter/CODE_GUIDE.md) | [01 exact pre-filter](../research/01_exact_prefilter/STUDY.md) |
| [02 IVF post-filter guide](02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md) | [02 IVF post-filter](../research/02_ivf_postfilter/STUDY.md) |
| [03 FAISS bitmap guide](03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md) | [03 FAISS bitmap](../research/03_faiss_bitmap/STUDY.md) |
| [04 PABP code guide](04_pabp/pabp/CODE_GUIDE.md) | [04 PABP study and learning](../research/04_pabp/STUDY.md) |

The research-only benchmark and plotting scripts are cataloged in the [shared comparison guide](../research/05_comparison/FOUR_METHOD_COMPARISON_GUIDE.md). Shared metric calculations are in [`research/05_comparison/metrics/`](../research/05_comparison/metrics/). The research runner adds these package roots to `sys.path` so imports keep their ordinary package names despite the numbered organizational folders.
