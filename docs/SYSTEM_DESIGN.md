# System design and implementation

## Filtered IVF search

Inputs are a base-vector array, a query vector, a Boolean eligibility mask, `k`, and IVF parameters. The current prototype builds PABP summaries for the active mask. A summary is true when at least one vector in a block is eligible.

```mermaid
flowchart LR
    V["Base vectors + IDs"] --> I["FAISS IVF index"]
    M["Eligibility mask"] --> S["Build block summaries"]
    I --> L["IVF list IDs"]
    L --> S
    Q["Query vector"] --> C["Select nprobe centroids"]
    I --> C
    C --> B["Inspect summaries in selected lists"]
    S --> B
    B -->|"No eligible ID"| X["Skip block"]
    B -->|"May contain eligible IDs"| F["Check individual mask values"]
    M --> F
    F --> D["Score eligible vectors"]
    D --> T["Return up to k IDs"]
```

A Boolean summary is constructed from the current predicate mask, so changing the predicate requires constructing another set of summaries. The build cost is recorded separately from query latency. Blocks keep the order of FAISS list IDs and contain at most `block_size` complete vectors.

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

```mermaid
flowchart TD
    NB["notebooks/filtered_search_colab.ipynb"] --> CLI["scripts/run_benchmark.py"]
    CLI --> SUITE["scripts/run_suite.py"]
    SUITE --> PREP["scripts/prepare_datasets.py"]
    PREP --> HDF["scripts/prepare_hdf5.py"]
    CLI --> CORE["src/pabp/search.py"]
    SUITE --> CORE
    CLI --> OUT["scripts/summarize.py"]
    CUSTOM["scripts/search_custom_data.py"] --> CORE
    CORE --> FAISS["FAISS"]
    CORE --> NUMPY["NumPy"]
    HDF --> H5PY["h5py"]
    PREP --> ARROW["PyArrow for Cohere shards"]
    OUT --> FILES["CSV + Markdown + JSON"]
    FIG["scripts/visualize_results.py"] --> CHARTS["Published tables + SVG figures"]
```

| Component | Functions or responsibility |
| --- | --- |
| `src/pabp/search.py` | `build_ivf`, `exact_prefilter`, `ivf_postfilter`, `faiss_bitmap`, `build_pabp`, and `search_pabp` |
| `scripts/prepare_datasets.py` | Profile selection, dataset acquisition, preparation, and synthetic eligibility masks |
| `scripts/run_benchmark.py` | Shared index and ground truth, selected methods, validation, timing, and scenario output |
| `scripts/run_suite.py` | Scenario grid, sequential dataset execution, resume, and summary export |
| `scripts/search_custom_data.py` | Single comparison for user-supplied NumPy arrays and an optional Boolean mask |
| `scripts/visualize_results.py` | Figures and reference table from published scenario summaries |

These diagrams describe the repository implementation. For a report or slides, export them to a suitable figure format and review the final rendering and labels.
