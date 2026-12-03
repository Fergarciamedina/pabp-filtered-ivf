# Predicate-Aware Block Pruning for Filtered IVF Search

This project compares four filtered vector-search methods on five vector datasets. B0 exhaustive KNN supplies the exact filtered answer. B1 exact pre-filtering, B2 IVF post-filtering and B3 FAISS bitmap are the comparison methods. B4 PABP adds reusable category summaries to IVF blocks. The project measures retrieval quality, search work, memory and latency under controlled metadata filters.

All five benchmark families—SIFT, GIST, Deep, GloVe and Cohere Wikipedia—are represented and evaluated as dense, fixed-width vectors. PABP's block pruning skips groups of IVF rows based on categorical summaries; it does not make the vectors sparse. Here, *dense* describes the vector representation and storage, not a guarantee that every coordinate is nonzero. See the [dataset inventory](research/05_comparison/DATASETS.md) and [PABP study](research/04_pabp/STUDY.md) for details and the distinction from sparse-retrieval work such as SEISMIC.

[Open the interactive lecture](https://fergarciamedina.github.io/pabp-filtered-ivf/) · [HTML source](research/04_pabp/learning/kmeans-ivf-pabp-lecture.html) · [Research catalog](research/RESEARCH_CATALOG.md) · [Code catalog](src/CODE_CATALOG.md) · [Tests](tests/TESTS_GUIDE.md) · [Comparison and results](research/05_comparison/FOUR_METHOD_COMPARISON_GUIDE.md) · [Five-dataset evaluation map](research/05_comparison/results/scalability_5sizes/CAMPAIGN_MAP.md)

## System architecture

![Complete PABP system architecture: five dense vector families feed a shared FAISS IVF index; category bits are summarized per block, query filters skip blocks with no eligible IDs, and ranked results are evaluated against three baselines.](research/05_comparison/architecture/figures/complete_system_architecture.svg)

[Open full-size SVG](research/05_comparison/architecture/figures/complete_system_architecture.svg) · [Diagram source](research/05_comparison/architecture/build_stage_diagrams.py) · [Architecture and method-stage guide](research/05_comparison/architecture/STAGE_DIAGRAMS.md) · [Code execution flow](research/05_comparison/architecture/EXECUTION_FLOW.md) · [PABP implementation map](research/04_pabp/docs/ARCHITECTURE.md)

## Repository structure

```text
src/                         Reusable implementation, grouped in reading order
├── 00_knn_reference/knn/     Exact filtered-neighbor reference
├── 01_exact_prefilter/exact_prefilter/
├── 02_ivf_postfilter/ivf_postfilter/
├── 03_faiss_bitmap/faiss_bitmap/
└── 04_pabp/pabp/             Public API, shared IVF primitives and PABP
research/                    Method studies, evaluation and results
├── data/                     Raw source cache and dataset provenance
├── 00_knn_reference/<dataset>/
├── 01_exact_prefilter/<dataset>/
├── 02_ivf_postfilter/<dataset>/
├── 03_faiss_bitmap/<dataset>/
├── 04_pabp/                   Study, dataset results, docs and one learning HTML
└── 05_comparison/             Shared evaluation, metrics, results and figures
    └── results/scalability_5sizes/
        ├── CAMPAIGN_MAP.md
        ├── by_dataset/<dataset>/{random,correlated}/
        ├── across_datasets/figures/{random,correlated,shared}/
        └── campaign_summary/
```

Each method's research study links to its implementation guide and source. Shared IVF construction and ranking helpers live in `src/04_pabp/pabp/ivf.py`; `src/04_pabp/pabp/search.py` preserves convenient imports for the comparison runner.

## Data model and metadata

Each vector is one row in the indexed base matrix. Its row position is the internal vector ID used by IVF and by the aligned metadata column. A practical database row can also contain an external image, document or product ID and other fields. The embedding is a vector-valued column; it is not a single scalar cell in the search index.

SIFT, GIST, Deep and GloVe are supplied as HDF5 (`.hdf5`) files. Their `train` arrays supply base vectors and `test` supplies held-out queries. Cohere Wikipedia is supplied as Parquet shards (`.parquet`). Each row includes a passage vector in `emb` and its `_id`, `title`, `text` and `url`. The runner stages both source formats as dense float32 NumPy matrices (`base.npy` and `queries.npy`). [Exact filenames and schemas](research/05_comparison/DATASETS.md#source-file-structure)

The benchmark generates separate seeded random or vector-correlated eligibility masks. Every method receives the same eligible row set. The public API also accepts a category field supplied by the caller. [Dataset inventory and label generation](research/05_comparison/DATASETS.md) · [API usage](research/04_pabp/docs/API_AND_USAGE.md)

The lecture's 16-row image catalog is a synthetic teaching example. It shows the embedding coordinates alongside IDs and synthetic `collection` labels. Its values are not any of the five benchmark datasets.

## Install and use

Use Python 3.11 on Linux or macOS. Install the package and research dependencies with:

```bash
bash setup.sh
source .venv/bin/activate
```

The public API and command-line examples are in [PABP API and usage](research/04_pabp/docs/API_AND_USAGE.md). The package builds the IVF index and PABP summaries in memory when constructing `PABPIndex`; experiments rebuild them when they run. Raw datasets, prepared arrays, generated masks and local campaign outputs are kept outside version control.

## Reproduce and inspect results

Read the [comparison guide](research/05_comparison/FOUR_METHOD_COMPARISON_GUIDE.md) for the evaluator and the [reproduction guide](research/05_comparison/REPRODUCTION_GUIDE.md) for commands and data acquisition. Recorded results include the main `nprobe=8` campaign, the parameter sweeps and the [SIFT ablation with three repeat runs](research/05_comparison/results/pabp_ablation/PABP_ABLATION.md). Detailed campaign suites and the earlier reference run remain in the ignored `results/local_archive/` directory. [Tracked artifacts](research/05_comparison/results/RECORDED_EXPERIMENTS.md#version-controlled-result-artifacts)

The local `project/data/` workspace folder is outside this repository. Its stages are `input/raw_dataset/<dataset>/source/` for raw sources, `process/<dataset>/` for prepared metadata and historical generated masks, and `output/` for optional API responses saved by a caller. The benchmark writes research runs under `research/05_comparison/results/`; each run has its own predicates and per-query outputs. The active runner's default source location is `research/data/sources/`, which is Git-ignored. Use `--data-dir /path/to/project/data/input/raw_dataset` to point to the workspace sources. [Dataset provenance](research/data/DATA_PROVENANCE.md) and the [dataset inventory](research/05_comparison/DATASETS.md) explain acquisition, partitioning and generated outputs.

## Method links

| Method | Study | Reusable code |
|---|---|---|
| B1 · Exact pre-filter | [Study](research/01_exact_prefilter/STUDY.md) | [Code guide](src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md) · [`__init__.py`](src/01_exact_prefilter/exact_prefilter/__init__.py) |
| B2 · IVF post-filter | [Study](research/02_ivf_postfilter/STUDY.md) | [Code guide](src/02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md) · [`__init__.py`](src/02_ivf_postfilter/ivf_postfilter/__init__.py) |
| B3 · FAISS bitmap | [Study](research/03_faiss_bitmap/STUDY.md) | [Code guide](src/03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md) · [`__init__.py`](src/03_faiss_bitmap/faiss_bitmap/__init__.py) |
| B4 · PABP | [Study and learning material](research/04_pabp/STUDY.md) | [Code guide](src/04_pabp/pabp/CODE_GUIDE.md) · [Public API](research/04_pabp/docs/API_AND_USAGE.md) |

The shared comparison contains the experiment scripts, protocol, configurations, metrics, result audits, plots and dataset inventory. [Code catalog](src/CODE_CATALOG.md) · [Research catalog](research/RESEARCH_CATALOG.md)

## Acknowledgements

See [data, software and research attribution](research/ACKNOWLEDGEMENTS.md).
