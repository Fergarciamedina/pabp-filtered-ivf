# Code and data execution flow

Location `research/05_comparison/architecture/` · [Repository overview](../../../README.md) · [Reproduction commands](../REPRODUCTION_GUIDE.md) · [Dataset inventory and input details](../DATASETS.md) · [Code catalog](../../../src/CODE_CATALOG.md)

This map follows a campaign from configuration and retained source files through one dataset at a time, four method calls, exact references, metrics and plots. It shows the current code paths. It is a reading map; it does not replace the method-specific code guides.

The diagrams use rounded terminals for start/end, parallelograms for data entering or leaving a process, rectangles for a single operation, double rectangles for a sub-process, diamonds for decisions, hexagons for input selection/mux, and cylinders for stored data. Where several method branches meet at the same node, that node is the merge point.

## Main flow

```mermaid
flowchart TD
    START([Start a campaign]) --> SETTINGS[/CLI options and JSON experiment settings/]
    SETTINGS --> STAGE{Requested stage?}
    STAGE -->|plan| PLAN[[Resolve datasets, sizes, scenarios and resource needs]]
    PLAN --> PLANOUT[/Resolved plan preview on stdout/]
    PLANOUT --> PLANEND([Review the plan])
    STAGE -->|run| PREFLIGHT[[Check RAM, disk, config and run ID]]
    STAGE -->|export| EXPORTONLY[[Rebuild suite summaries from completed cases]]
    EXPORTONLY --> EXPORTDONE[/Suite summaries regenerated/]
    EXPORTDONE --> EXPORTEND([Review exported summaries])
    PREFLIGHT --> FIT{Will the requested workloads fit?}
    FIT -->|No| STOP([Stop with resource details or record exclusions])
    FIT -->|Yes| SAVEPLAN[(Write or resume plan.json)]
    SAVEPLAN --> FAMILY{{Process each requested dataset in sequence}}
    FAMILY --> SOURCE{Input mode?}
    SOURCE -->|Registered family| RAW[/Read-only HDF5 or Parquet source/]
    SOURCE -->|Local vectors| LOCAL[/Base and query .npy matrices/]
    RAW --> ADAPTER[[Acquire if requested, validate and stage the largest requested prefix]]
    LOCAL --> ADAPTER
    ADAPTER --> ARRAYS[(Staged arrays and manifest when preparation writes one)]
    ARRAYS --> PREFIX[Open arrays as memory-mapped prefixes]
    PREFIX --> PRED[[Hash prefixes and create seeded eligibility masks]]
    PRED --> NLOOP{{Run each requested N for this family}}
    NLOOP --> CASES{{Run each distribution, selectivity and parameter case}}
    CASES --> METHODS[[benchmark_cases.py calls B1, B2, B3, B4 and the exact KNN reference]]
    METHODS --> CASEOUT[(Per-query rows, references, summaries, timings and manifest)]
    CASEOUT --> MORE{More cases or sizes for this family?}
    MORE -->|Yes| CASES
    MORE -->|No| MORE_FAMILY{More families?}
    MORE_FAMILY -->|Yes| FAMILY
    MORE_FAMILY -->|No| SUITE[[Export suite summaries]]
    SUITE --> READY([Campaign records exported])
    READY --> POST{Run post-processing?}
    POST -->|Audit and plot| AUDIT[[audit_results.py checks saved outputs and quality]]
    AUDIT --> PLOTS[[visualize_results.py draws comparisons]]
    PLOTS --> DONE([Campaign ready for review])
    POST -->|No| DONE
```

**What gets loaded:** the runner does not load all five families together. It stages one family's largest requested prefix, then works through that family's smaller `N` values as prefix views. The temporary arrays for that family are removed when its staging context ends. Raw source files stay in their source store. Local `.npy` inputs are memory-mapped directly. Memory mapping avoids eagerly copying the whole prepared base matrix into Python memory; it does not make the search zero-copy or memory-free. FAISS keeps an IVF index in RAM, and the benchmark creates score, predicate and ranking arrays while it runs. Resource checks estimate whether each workload fits.

The three `--stage` values have different effects. `plan` resolves settings without running the campaign; `run` checks resources and executes or resumes cases; `export` rebuilds summary files from completed cases. Audit and plotting are separate commands after a run; the campaign runner does not launch them automatically. For registered datasets, downloading a missing source requires `--download`. The normal local run reads retained sources.

## Source selection and input contract

```mermaid
flowchart LR
    REQUEST[/Dataset IDs, counts N and Q/]
    REQUEST --> CHOOSE{{Select the source adapter}}
    CHOOSE --> HDF{One of four HDF5 families?}
    HDF -->|Yes| HDFREAD[[Read train and test slices in 4096-row chunks]]
    CHOOSE -->|Cohere Wikipedia| PARQUET[[Read required Parquet shards in 128-row batches]]
    CHOOSE -->|Custom family| NPY[/Supply base.npy and queries.npy/]
    HDFREAD --> HDFVALID{2-D, correct dimension, enough rows and finite?}
    PARQUET --> PQVALID{emb is 1024-D and finite; _id is unique?}
    NPY --> NPYVALID{2-D float32, finite, matching dimensions and enough rows?}
    HDFVALID -->|No| ERROR([Stop with input error])
    PQVALID -->|No| ERROR
    NPYVALID -->|No| ERROR
    HDFVALID -->|Yes| CONVERT[[Write float32 base.npy and queries.npy]]
    PQVALID -->|Yes| CONVERT
    NPYVALID -->|Yes| MMAP[[Memory-map the provided matrices]]
    CONVERT --> NORMALIZE{Metric is inner product?}
    NORMALIZE -->|Yes| UNIT[L2-normalize vectors; verify unit length]
    NORMALIZE -->|No, squared L2| CHECK[Keep vector coordinates]
    UNIT --> MANIFEST[(Prepared arrays, checksums and optional manifest)]
    CHECK --> MANIFEST
    MMAP --> MANIFEST
```

| Input | Required layout and fields | Current selection and checks |
| --- | --- | --- |
| SIFT, GIST, Deep and GloVe | Retained `.hdf5` file with 2-D `train` and `test` arrays. Base/query dimensions must match the registered family. | Read the first `N` train rows and `Q` test rows. Expected dimensions: 128, 960, 96 and 100. SIFT/GIST use squared L2; Deep/GloVe use normalized inner product. |
| Cohere Wikipedia | Pinned `simple` Parquet shards with `_id` and 1,024-D `emb` columns. IDs must be present and unique across selected base/query rows; embeddings must be finite. | Base prefix comes from shards `0000`–`0005`; held-out queries come from shard `0006`. Reads only shards needed for the requested maximum `N` plus the query shard. Embeddings are L2-normalized for inner product. |
| Other vector family, campaign mode | Two `.npy` files passed as `--base` and `--queries`. Both must be nonempty, 2-D, `float32`, finite, and have the same dimension. Base rows must cover the largest requested `N`; query rows must cover configured `Q`. | Add `--metric l2` or `--metric ip`. For cosine search, normalize base and query rows before using `ip`. This mode uses the supplied vectors and generated benchmark predicates. |
| Other vector family, custom-metadata mode | `base.npy`, `queries.npy`, plus either `categories.npy` (one integer 0–63 per base row) or `mask.npy` (one Boolean per base row). | Use `search_custom_data.py`; set `N`, `Q`, `k`, metric, methods and output directory. Categories or the eligibility mask are passed unchanged to the selected methods. |

The standard adapters do not edit HDF5 or Parquet sources. With the project workspace layout, point `--data-dir` to `../data/input/raw_dataset/`; each family then lives under `<dataset_id>/source/`. If another source uses a different file format, convert it to the required `.npy` matrices or implement a reader in `prepare_datasets.py`. To add a registered family, update `DIMENSIONS`, `METRICS`, `SOURCE_ROWS`, source filenames and byte sizes, `source_assets`, and the preparation/validation branch in `prepare_datasets.py` and `prepare_hdf5.py`. Dataset IDs and source paths are documented in [DATASETS.md](../DATASETS.md).

Downloading and indexing a prefix are separate. The HDF5 downloader retains and hashes the complete source file; `N` limits the rows copied to staged arrays, not the download size. Cohere acquisition retains and hashes the complete Parquet shards needed to cover the requested prefix plus its query shard. Conversion reads only the needed row batches. Hashing streams through files; it does not load the entire raw file into RAM. In all cases the raw inputs are read-only; generated normalized arrays and masks are stored separately.

## One family through preparation and experiment sizes

```mermaid
flowchart TB
    FAMILY([Current dataset family]) --> MAX[[Choose maximum requested N for this family]]
    MAX --> STAGE[[prepare_datasets.py stages only that prefix and Q queries]]
    STAGE --> MAPPED[(Temporary float32 arrays plus manifest)]
    MAPPED --> OPEN[[benchmark_cases.py opens arrays with mmap_mode=r]]
    OPEN --> VALID{Shapes, metric, checksum and manifest agree?}
    VALID -->|No| ERROR([Stop; do not benchmark mismatched inputs])
    VALID -->|Yes| HASH[[Hash each requested nested prefix]]
    HASH --> SCORES[Generate seeded random and/or vector-projection scores]
    SCORES --> SIZE{{For each configured N in ascending order}}
    SIZE --> MASK[[Create/reuse row-aligned masks for each selectivity]]
    MASK --> CASE{{For each selectivity and metadata layout}}
    CASE --> REP[[Run configured queries and timed repetitions]]
    REP --> NEXT{More cases or N values?}
    NEXT -->|Yes| CASE
    NEXT -->|No| RELEASE([Remove staged arrays when this family finishes])
```

The JSON experiment config controls `sizes`, `queries`, `warmup`, `repetitions`, `seed`, `selectivities`, `distributions`, IVF `nlist`/`nprobe`, PABP `block_size`, B2 `candidate_budget` and per-family caps. The source datasets do not supply the benchmark's controlled eligibility labels: the runner generates row-aligned random or vector-correlated masks for each configured selectivity and passes the same eligibility to all four methods. Cohere's `_id`, title and text are provenance/content fields, not the benchmark predicate. `--config` selects an experiment config; CLI flags and `PABP_DATA_DIR`/`PABP_RESULTS_DIR` select paths. The raw source layout is `<data-dir>/<dataset_id>/source/` (default `research/data/sources/`); `--results-dir` sets the campaign root (default `research/05_comparison/results/`); `--work-dir` sets temporary staging (default the OS temp directory); `--run-id` names the campaign. Do not edit code to move inputs or outputs. See the [reproduction guide](../REPRODUCTION_GUIDE.md) for exact commands and available config files.

For each family the runner stages the largest requested prefix once, then evaluates nested `N` values against that staged array. It does **not** reload the raw file for every `N`, and it does **not** load all families at once. HDF5 slices are copied in chunks of 4,096 rows; Cohere Parquet is read in batches of 128 rows. Prepared arrays are memory-mapped for prefix access. Local `.npy` inputs are opened directly as memory maps. Each registered family receives its own temporary staging directory; the caller's local arrays stay at their supplied paths.

## Four methods and exact references

```mermaid
flowchart TD
    INPUTS[/Same base prefix, held-out queries, distance metric and eligibility predicate/] --> SPLIT{{benchmark_cases.py}}
    SPLIT --> B1[[B1 exact pre-filter]]
    SPLIT --> SHARED[(Shared FAISS IndexIVFFlat in memory)]
    SPLIT --> KNN[[Exhaustive KNN reference]]
    SHARED --> B2[[B2 IVF post-filter]]
    SHARED --> B3[[B3 FAISS bitmap]]
    SHARED --> B4[[B4 PABP]]
    B1 --> FILTERED[/Exact eligible top-k/]
    KNN --> ALLSCORES[/Score the full base, then apply the same predicate/]
    ALLSCORES --> GT[(Exact filtered IDs and full-scan cost)]
    B2 --> CANDIDATES[/Take fixed unfiltered candidate pool, then filter/]
    B3 --> BITMAP[/Apply eligibility bitmap during IVF scan/]
    B4 --> BUILD[[OR category bits within each consecutive block]]
    BUILD --> QUERY[/Probe IVF lists and encode allowed categories/]
    QUERY --> TEST{Block word AND allowed word equals zero?}
    TEST -->|Yes| SKIP[[Skip every ID in that block]]
    TEST -->|No| ROWS[[Check row categories; score eligible vectors]]
    SKIP --> RANK[[Rank candidates and return up to k IDs]]
    ROWS --> RANK
    CANDIDATES --> METRICS[[Compare outputs with exact filtered IDs]]
    BITMAP --> METRICS
    RANK --> METRICS
    FILTERED --> METRICS
    GT --> METRICS
    METRICS --> RESULT[(Recall, completeness, latency, QPS, work, build and memory records)]
```

The exhaustive KNN reference is a **reference**, not a fifth contender. It scores the full base for each query and applies the same eligibility predicate afterward; those scores are reused across that predicate's selectivities. B1 also computes the exact filtered target by scoring eligible rows. B2–B4 share the IVF index within each case. The comparison plots report B1–B4; the KNN scan cost is recorded separately.

## Output files and next processes

```mermaid
flowchart LR
    MASKGEN[[run_scalability.py creates and saves predicates]] --> MASKS[(predicates/<family>/n<N>/*.npy)]
    MASKGEN --> CASE[[benchmark_cases.py]]
    CASE --> PERQUERY[(cases/n<N>/<family>/<scenario>/raw.csv)]
    CASE --> KREF[(knn_reference.csv)]
    CASE --> CASEMETA[(run.json and timing.json)]
    CASE --> CASESUMMARY[(summary.csv and summary.md)]
    PERQUERY --> EXPORT[[export_suite: experiment_suite.py]]
    KREF --> EXPORT
    CASEMETA --> EXPORT
    CASESUMMARY --> EXPORT
    EXPORT --> AGG[(suite_summary.csv, b3_b4_comparison.csv, analysis.md)]
    AGG --> AUDIT[[audit_results.py]]
    AUDIT --> CHECKS[(correctness_audit.json)]
    AGG --> PLOT[[visualize_results.py]]
    PLOT --> FIGS[/SVG figures saved under comparison/]
    AGG --> METHODPAGES[[organize_dataset_results.py]]
    METHODPAGES --> STUDIES[/Per-method, per-dataset result pages and metric tables/]
```

| Artifact | Location | Purpose |
| --- | --- | --- |
| Plan and progress | `research/05_comparison/results/local_archive/suites/<run-id>/plan.json`, `progress.json` | Resolved settings, resource exclusions, completion state, elapsed wall time and phase timers. This whole output tree is ignored by Git. |
| Per-case details | `cases/n<N>/<dataset>/<scenario>/raw.csv`, `knn_reference.csv`, `run.json`, `timing.json`, `summary.csv`, `summary.md` | Query-level method results and costs, exact references, checksums/configuration, elapsed phases, and case summaries. |
| Generated predicates | `predicates/<dataset>/n<N>/*.npy` | Reusable random or vector-correlated eligibility masks for a resumed campaign. |
| Campaign summaries | `suite_summary.csv`, `b3_b4_comparison.csv`, `analysis.md` | Aggregated method metrics and paired B3/B4 comparisons. |
| Audit and figures | `correctness_audit.json`, `comparison/` | Recomputed quality checks and SVG plots. |
| Curated result pages | `research/<method>/<dataset>/` | Method-specific result summaries and per-dataset metrics. The shared multi-method comparison stays in `research/05_comparison/results/`. |

The project keeps one Colab notebook, [`filtered_search_colab.ipynb`](../notebooks/filtered_search_colab.ipynb), because the [reproduction guide](../REPRODUCTION_GUIDE.md#google-colab-cpu) uses it as an alternate CPU runner that stores sources and results in Drive. Local reproduction uses `run_scalability.py`; the notebook is not required for local runs.

## Public PABP query path

```mermaid
flowchart LR
    CALLER[/Arrays or records plus category field/]
    CALLER --> API[[PABPIndex or pabp-query CLI]]
    API --> VALIDATE[[Validate vectors, categories and IDs]]
    VALIDATE --> INDEX[[Build IVF and PABP block summaries in memory]]
    QUERY[/Query vector, allowed categories and k/] --> SEARCH[[Probe IVF, test blocks, score eligible survivors]]
    INDEX --> SEARCH
    SEARCH --> RESPONSE[/Ranked IDs, scores and work counters/]
    RESPONSE --> SERIALIZE{CLI output?}
    SERIALIZE -->|yes| JSONL[/One JSONL response per query/]
    SERIALIZE -->|no| RETURN([Return QueryResult to caller])
```

The public API can use caller-supplied metadata. Its results are top-k query responses, separate from a research campaign's per-query timing and metric records. See [API and usage](../../04_pabp/docs/API_AND_USAGE.md) and the [PABP code guide](../../../src/04_pabp/pabp/CODE_GUIDE.md).
