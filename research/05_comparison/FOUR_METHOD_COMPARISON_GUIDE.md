# Four-Method Comparison Guide

[Research guide](../RESEARCH_CATALOG.md) · [Source guide](../../src/CODE_CATALOG.md) · [Execution flow](architecture/EXECUTION_FLOW.md) · [Scope and evidence](PROJECT_SCOPE_AND_EVIDENCE.md) · [Recorded results and figures](results/RECORDED_EXPERIMENTS.md)

This directory evaluates B1 exact pre-filter, B2 IVF post-filter, B3 FAISS bitmap and B4 PABP on shared inputs. An exhaustive full-base [KNN reference](../00_knn_reference/STUDY.md) independently supplies exact filtered top-k IDs; it is not counted as a competing method. The runner imports each reusable search implementation from `src/`. [Method studies](../RESEARCH_CATALOG.md)

| Step | Entry point |
| --- | --- |
| Configure workloads | [Experiment settings](configs/) and [benchmark protocol](BENCHMARK_PROTOCOL.md) |
| Run or resume a campaign | [run_scalability.py](run_scalability.py) |
| Compare the four methods on custom arrays | [search_custom_data.py](search_custom_data.py) |
| Inspect preparation, timing and aggregation | [benchmark_cases.py](benchmark_cases.py), [experiment_suite.py](experiment_suite.py) and [summarize.py](summarize.py) |
| Audit returned IDs and regenerate plots | [audit_results.py](audit_results.py) and [visualize_results.py](visualize_results.py) |

The recorded archives, reference CSVs and figures are in [results/](results/RECORDED_EXPERIMENTS.md). Use the reproduction guide for exact commands, source acquisition and historical revisions. [Reproduction guide](REPRODUCTION_GUIDE.md) · [Experimental rationale](EXPERIMENTAL_RATIONALE.md)
