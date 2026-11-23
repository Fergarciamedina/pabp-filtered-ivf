# System design and implementation

## Categorical block pruning

![PABP build and query architecture](figures/pabp_architecture.svg)

PABP partitions each FAISS inverted list into consecutive blocks of up to `block_size` IDs. The categorical version stores one `uint64` per block. Bit `c` is set if at least one vector in that block has category `c`. The same summaries support different equality or union predicates over the same indexed category column.

For each query, the prototype probes the nearest `nprobe` centroids and intersects each selected block's bitset with the allowed categories. A zero intersection skips the entire block. For surviving blocks, it checks each ID's category, scores eligible vectors, and returns up to `k` IDs. Build and query phases are measured separately.

## Four execution paths

```mermaid
flowchart TD
    IN["Query + mask + k"] --> B1["B1: mask → exact distances → top k"]
    IN --> B2["B2: IVF candidates → mask → top k"]
    IN --> B3["B3: IVF + FAISS bitmap selector → top k"]
    IN --> B4["B4: IVF lists → block summaries → mask → top k"]
    B1 --> GT["Filtered ground truth"]
    B2 --> R["Recall, completeness, latency and work"]
    B3 --> R
    B4 --> R
    GT --> R
```

## Software components

![Benchmark, dataset, search, and output modules](figures/software_components.svg)

| Component | Functions or responsibility |
| --- | --- |
| `src/pabp/search.py` | `build_ivf`, `exact_prefilter`, `ivf_postfilter`, `faiss_bitmap`, `build_pabp`, and `search_pabp` |
| `src/pabp/categorical_blocks.py` | Reusable block bitsets and category predicate lookup |
| `scripts/prepare_datasets.py` | Profile selection, dataset acquisition, preparation, and synthetic eligibility masks |
| `scripts/run_benchmark.py` | Shared index and ground truth, selected methods, validation, timing, and scenario output |
| `scripts/run_suite.py` | Scenario grid, sequential dataset execution, resume, and summary export |
| `scripts/search_custom_data.py` | Single comparison for user-supplied NumPy arrays and an optional Boolean mask |
| `scripts/visualize_results.py` | Figures and reference table from published scenario summaries |

## Implementation versions

| Version | Summary construction | Reuse | Measurement record |
| --- | --- | --- | --- |
| `mask` | One Boolean per block for the active eligibility mask | Across queries with that mask | Historical small and medium runs |
| `categorical` | One packed presence bitset per block for a fixed category column | Across predicates sharing the category column and block size | Separate rebenchmarks |

The benchmark encodes each vector's joint membership in the seeded eligibility masks as its category. Four predicates yield up to 16 possible categories. This construction preserves the exact eligible IDs of the original experiments and is specific to the benchmark. The index itself accepts integer category IDs from 0 through 63 and an equality or union predicate. Arbitrary expressions, range semantics, and combinations of independent metadata fields require additional predicate compilation or a different representation. See the [evaluation protocol](EXPERIMENTS.md).
