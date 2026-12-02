# System design and implementation

Location `research/04_pabp/docs/` · [Research catalog](../../RESEARCH_CATALOG.md) · [Code catalog](../../../src/CODE_CATALOG.md)

## Categorical block pruning

[PABP build and query stages](../../05_comparison/architecture/figures/pabp_stages.svg) · [PABP code guide](../../../src/04_pabp/pabp/CODE_GUIDE.md)

PABP partitions each FAISS inverted list into consecutive blocks of up to `block_size` IDs. A block stores one `uint64` whose bit `c` indicates whether the block contains a vector in category `c`. The summaries support equality and unions of categories over one indexed metadata column with up to 64 values.

For each query, PABP probes the nearest `nprobe` IVF centroids. It intersects the presence bitsets of the selected lists with the allowed-category bitset. A zero intersection proves that a block has no eligible ID. PABP checks categories only in surviving blocks, scores eligible vectors in batches and returns up to `k` IDs. Summary construction runs once for a fixed category column and block size.

[Inputs and outputs of B1–B4](../../05_comparison/METHOD_CONTRACTS.md)

## Software components

[Complete project architecture and per-method diagrams](../../05_comparison/architecture/STAGE_DIAGRAMS.md)

| Component | Responsibility |
| --- | --- |
| [run_scalability.py](../../05_comparison/run_scalability.py) | Resolve indexed counts, check resources and resume a campaign. |
| [prepare_datasets.py](../../05_comparison/prepare_datasets.py) · [scalability_inputs.py](../../05_comparison/scalability_inputs.py) | Acquire sources, stage arrays, identify prefixes and construct eligibility masks. |
| [ivf.py](../../../src/04_pabp/pabp/ivf.py) · [B1](../../../src/01_exact_prefilter/exact_prefilter/) · [B2](../../../src/02_ivf_postfilter/ivf_postfilter/) · [B3](../../../src/03_faiss_bitmap/faiss_bitmap/) | Build the shared FAISS IVF index and run the three baseline blocks. |
| [index.py](../../../src/04_pabp/pabp/index.py) | Public API for indexing records and querying with selected metadata values. |
| [`categorical_blocks.py`](../../../src/04_pabp/pabp/categorical_blocks.py) | Build reusable bitsets with `build_categorical_blocks` and prune with `search_categorical`. |
| [benchmark_cases.py](../../05_comparison/benchmark_cases.py) · [experiment_suite.py](../../05_comparison/experiment_suite.py) | Validate, time and aggregate scenario outputs. |
| [audit_results.py](../../05_comparison/audit_results.py) · [visualize_results.py](../../05_comparison/visualize_results.py) | Recompute quality metrics and render measured comparisons. |

The benchmark builds a separate categorical column for each metadata distribution. The category encodes joint membership in the four selectivity masks for that distribution. B1–B3 receive those same memberships as eligible IDs or a bitmap. PABP translates each predicate into allowed categories and reuses the block bitsets. [Experimental protocol](../../05_comparison/BENCHMARK_PROTOCOL.md)
