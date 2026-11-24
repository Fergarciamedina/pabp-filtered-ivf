# System design and implementation

## Categorical block pruning

![PABP build and query architecture](../../docs/figures/pabp_blocks.svg)

[Editable Draw.io source](../../docs/figures/pabp_blocks.drawio)

PABP partitions each FAISS inverted list into consecutive blocks of up to `block_size` IDs. A block stores one `uint64` whose bit `c` indicates whether the block contains a vector in category `c`. The summaries support equality and unions of categories over one indexed metadata column with up to 64 values.

For each query, PABP probes the nearest `nprobe` IVF centroids. It intersects the presence bitsets of the selected lists with the allowed-category bitset. A zero intersection proves that a block has no eligible ID. PABP checks categories only in surviving blocks, scores eligible vectors in batches and returns up to `k` IDs. Summary construction runs once for a fixed category column and block size.

[Inputs and outputs of B1–B4](BLOCKS.md)

## Software components

![Benchmark inputs, four search methods and measurement outputs](figures/evaluation_blocks.svg)

[Editable Draw.io source](figures/evaluation_blocks.drawio)

| Component | Responsibility |
| --- | --- |
| [run_scalability.py](../run_scalability.py) | Resolve indexed counts, check resources and resume a campaign. |
| [prepare_datasets.py](../prepare_datasets.py) · [scalability_inputs.py](../scalability_inputs.py) | Acquire sources, stage arrays, identify prefixes and construct eligibility masks. |
| [ivf.py](../../src/pabp/ivf.py) · [B1–B3](../../src/pabp/baselines/) | Build the shared FAISS IVF index and run the three baseline blocks. |
| [index.py](../../src/pabp/index.py) | Public API for indexing records and querying with the selected metadata values. |
| [categorical_blocks.py](../../src/pabp/categorical_blocks.py) | Build reusable bitsets with `build_categorical_blocks` and prune with `search_categorical`. |
| [benchmark_cases.py](../benchmark_cases.py) · [experiment_suite.py](../experiment_suite.py) | Validate, time and aggregate scenario outputs. |
| [audit_results.py](../audit_results.py) · [visualize_results.py](../visualize_results.py) | Recompute quality metrics and render measured comparisons. |

The benchmark builds a separate categorical column for each metadata distribution. The category encodes joint membership in the four selectivity masks for that distribution. B1–B3 receive those same memberships as eligible IDs or a bitmap. PABP translates each predicate into allowed categories and reuses the block bitsets. [Experimental protocol](EXPERIMENTS.md)
