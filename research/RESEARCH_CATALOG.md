# Research catalog

Read the numbered folders in order. `00` is the exhaustive filtered-neighbor reference, `01`–`04` are the four evaluated methods, and `05` holds experiments that compare methods under shared inputs. Dataset-specific results live in the corresponding method and dataset folder; cross-method comparison tables live in `05_comparison`.

| Order | Research folder | What is inside | Implementation |
|---|---|---|---|
| 00 | [KNN reference](00_knn_reference/) | Exact filtered top-k reference and per-dataset measurements; not a competing method. | [Code guide](../src/00_knn_reference/knn/CODE_GUIDE.md) |
| 01 | [Exact pre-filter](01_exact_prefilter/) | Method study and per-dataset results for B1. | [Code guide](../src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md) |
| 02 | [IVF post-filter](02_ivf_postfilter/) | Method study and per-dataset results for B2. | [Code guide](../src/02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md) |
| 03 | [FAISS bitmap](03_faiss_bitmap/) | Method study and per-dataset results for B3. | [Code guide](../src/03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md) |
| 04 | [PABP](04_pabp/) | Method study, per-dataset results, API/architecture docs and the single interactive learning HTML. | [Code guide](../src/04_pabp/pabp/CODE_GUIDE.md) · [Learning HTML](04_pabp/learning/kmeans-ivf-pabp-lecture.html) |
| 05 | [Shared comparison](05_comparison/) | Shared benchmark scripts, metric definitions, configurations, result generation, cross-method and cross-dataset figures. | Evaluation code, not a reusable search method. |

## Shared evaluation entry points

[`05_comparison/`](05_comparison/FOUR_METHOD_COMPARISON_GUIDE.md) owns the common protocol and runs all four methods on the same dataset, query set, generated predicate and scenario. Its `metrics/` folder defines measures shared across methods; it does not duplicate method-specific search code.

| Artifact | Purpose |
|---|---|
| [Dataset inventory](05_comparison/DATASETS.md) | Shapes, source splits, dataset-specific details and benchmark inputs. |
| [Data provenance](data/DATA_PROVENANCE.md) | Where the five source families come from, how to acquire them, and how source rows are assigned to base and query roles. |
| [Metric catalog](05_comparison/metrics/METRIC_CATALOG.md) | Metric definitions, inputs, outputs and implementation locations. |
| [Benchmark protocol](05_comparison/BENCHMARK_PROTOCOL.md) | Shared scenarios, predicate generation, queries and measurement protocol. |
| [Reproduction guide](05_comparison/REPRODUCTION_GUIDE.md) | Acquire data, configure paths and rerun or inspect campaigns. |
| [Recorded experiments](05_comparison/results/RECORDED_EXPERIMENTS.md) | Tracked summaries and figures; detailed local archives are Git-ignored. |
| [Five-dataset evaluation map](05_comparison/results/scalability_5sizes/CAMPAIGN_MAP.md) | Evaluation order: dataset → metadata distribution → selectivity and size → B1–B4 against the KNN reference. |
| [Acknowledgements](ACKNOWLEDGEMENTS.md) | Dataset, software, related work and teaching-material attribution. |

## Reading and result layout

```text
research/
├── data/DATA_PROVENANCE.md
├── 00_knn_reference/<dataset>/
├── 01_exact_prefilter/<dataset>/
├── 02_ivf_postfilter/<dataset>/
├── 03_faiss_bitmap/<dataset>/
├── 04_pabp/
│   ├── <dataset>/                 # PABP results for that dataset
│   ├── docs/                      # PABP API and architecture
│   └── learning/                  # one HTML for the four methods, with PABP detail
└── 05_comparison/
    ├── metrics/                   # shared metric catalog and calculations
    └── results/
        ├── .../by_dataset/        # B1–B4 together for a dataset
        │   └── <dataset>/        # dataset-specific comparison
        │       ├── random/       # random eligibility scenarios and KNN reference
        │       └── correlated/   # vector-correlated scenarios and KNN reference
        ├── .../across_datasets/   # dataset panels and aggregate comparisons
        │   └── figures/          # random/, correlated/ and shared/ plots
        └── .../campaign_summary/  # protocol, audit and runtime measurements
```

Raw source files are inputs. The controlled category predicates are generated separately per experiment and shared across B1–B4; they do not edit source files. See the [data provenance guide](data/DATA_PROVENANCE.md) for source acquisition and the [comparison protocol](05_comparison/BENCHMARK_PROTOCOL.md) for generated labels and evaluation processing.

[Reusable code catalog](../src/CODE_CATALOG.md) · [Repository overview](../README.md)
