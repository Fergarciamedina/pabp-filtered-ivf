# Datasets and indexed counts

Location `research/05_comparison/` · [Research guide](../RESEARCH_CATALOG.md) · [Hardware and scale rationale](../05_comparison/EXPERIMENTAL_RATIONALE.md#dataset-size-and-hardware)

All experiments use precomputed source vectors. Filter metadata are generated with fixed seeds to control selectivity and its association with vector structure. [Experimental protocol](../05_comparison/BENCHMARK_PROTOCOL.md) · [Dataset credits](../ACKNOWLEDGEMENTS.md)

| Dataset ID | Content | Dimensions | Source base / query rows | Metric and source |
| --- | --- | ---: | ---: | --- |
| `sift_128` | Local image feature descriptors | 128 | 1,000,000 / 10,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | Global image descriptors | 960 | 1,000,000 / 1,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | Learned image descriptors | 96 | 9,990,000 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | GloVe Twitter word embeddings | 100 | 1,183,514 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | Simple English Wikipedia text embeddings | 1,024 | 600,000 / 46,424 | Cosine · [Pinned Parquet source](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/tree/ade45fb52bd549f5e8c065636fe4160a43c2af36/simple) |

## Source file structure

| Dataset | Original filename or shards | Fields consumed |
| --- | --- | --- |
| SIFT | `sift-128-euclidean.hdf5` | `train` and `test`, each with 128 columns |
| GIST | `gist-960-euclidean.hdf5` | `train` and `test`, each with 960 columns |
| Deep | `deep-image-96-angular.hdf5` | `train` and `test`, each with 96 columns |
| GloVe | `glove-100-angular.hdf5` | `train` and `test`, each with 100 columns |
| Cohere Wikipedia | `0000.parquet` through `0005.parquet` for the available base pool, `0006.parquet` for held-out queries | `emb` contains the passage's 1,024 float32 coordinates. `_id` identifies the source passage. The stored `title`, `text` and `url` describe that passage. |

The HDF5 files contain dense float32 matrices. They also include arrays named `neighbors` and `distances` with 100 entries per source query. The evaluator recomputes exact filtered neighbors using the selected base prefix and the experiment's eligibility mask. For the 250k Cohere run, the base comes from all of `0000.parquet` and `0001.parquet` plus the first 50,000 rows of `0002.parquet`. The query vectors come from `0006.parquet`.

Preparation writes `base.npy` with shape `(N, d)` and `queries.npy` with shape `(Q, d)`, both in float32. The runner memory-maps these matrices. The source files stay read-only and each campaign writes its generated filter masks under `predicates/`.

## What the vectors represent

All five dataset families are consumed as dense, fixed-width numeric vectors. Their input arrays have one row per vector and one column per dimension; Cohere's Parquet `emb` field is converted into the same matrix form for evaluation. The benchmark does not use sparse-coordinate vector storage or sparse-vector retrieval. “Dense” describes this representation and does not require every coordinate to be nonzero.

This remains true across the different source types: handcrafted image descriptors (SIFT and GIST), learned image features (Deep), word embeddings (GloVe), and text-passage embeddings (Cohere Wikipedia). The project trains IVF centroids on the supplied vectors and evaluates filtered retrieval in the original vector space. PABP's categorical summaries are a separate metadata structure used to skip IVF blocks; that pruning does not change or sparsify the vectors.

| Family | Source material and representation | What similarity compares |
| --- | --- | --- |
| SIFT | Handcrafted 128-D descriptors of **local keypoints in images** from the TEXMEX SIFT benchmark. ANN-Benchmarks reads the published base and query files. [SIFT method](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Local visual patterns around keypoints |
| GIST | Handcrafted 960-D **global image descriptors** from the TEXMEX GIST benchmark, distributed as base and query vectors. [GIST method](https://doi.org/10.1023/A%3A1011139631724) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Overall image or scene structure |
| Deep | Learned **image embeddings** from the Deep1B `deep10M.fvecs` sample. The Deep1B team used GoogLeNet features compressed to 96 dimensions with PCA. ANN-Benchmarks splits the sample into base and query vectors. [Deep1B source](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Image feature similarity in a learned space |
| GloVe | A 100-D embedding per **token** from Stanford's Twitter 27B GloVe release. The ANN-Benchmarks loader retains vector coordinates and drops the token strings. [GloVe paper](https://aclanthology.org/D14-1162/) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Tokens with similar aggregate usage contexts |
| Cohere Wikipedia | A 1,024-D Cohere Embed V3 vector per **text passage** from the November 2023 Simple English Wikipedia snapshot. Its Parquet records include source ID, title, text and URL. [Cohere dataset card](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) | Contextual similarity between text passages |

The four HDF5 files used in this study identify query vectors by row within `test`. They lack the original image or token for a specific query row. The Cohere records include text and titles. The families span local handcrafted features, global handcrafted features, learned image features, token embeddings and passage embeddings. The same benchmark probes PABP across these different dimensions and vector distributions. The filter labels in the experiments are generated independently of the source's domain labels, either randomly or by projection onto the vectors. [Predicate design](../05_comparison/BENCHMARK_PROTOCOL.md#why-two-metadata-distributions)

## Indexed base, queries and validation

The protocol uses two source partitions per family. It reserves the query partition for evaluation so every query is held out from the indexed base and the IVF training sample. The word *validation* refers to the shorter 560-scenario run on those held-out queries. The experiment sweeps the configured values and reports their results.

| Role | SIFT, GIST, Deep and GloVe | Cohere Simple English Wikipedia |
| --- | --- | --- |
| Indexed base | First `N` rows from the HDF5 array named `train` | First `N` embeddings in shard order from `0000` to `0005` |
| IVF training | Seeded sample from the indexed base. At `nlist=128`, this uses 10,000 rows in the validated sizes. | Same rule applied to the Cohere base |
| Held-out queries | Rows 0–3 of HDF5 `test` in the completed local run | Rows 0–3 from the `emb` column of shard `0006` |
| 100-query reference run and planned full campaign | First 100 queries from the same held-out source | First 100 queries from the same held-out shard |

The Cohere Embed V3 source used here has 1,024 dimensions. The proposal listed 768 dimensions for the family. Cohere's publisher calls the packaged `simple` split `train`. The project assigns base and query roles by shard inside that split. The converter checks `_id` values for uniqueness across the selected base and queries. This check operates on passage records. [Exact selections and checksums](../05_comparison/BENCHMARK_PROTOCOL.md#query-inputs-and-selection)

## Why the base uses nested subsets

Nested source prefixes hold dataset identity and row order constant as `N` grows. For example, the 250k prefix contains the same first 100k rows used by the 100k experiment. Holding queries and the measurement protocol constant lets the study examine changes in recall, search work, latency and index cost as more vectors are indexed.

Subsets also bound the memory needed for input arrays, IVF storage and training, copied IDs, categorical metadata, PABP summaries and scoring buffers. Local validation ran on an Apple M4 CPU with 16 GB unified memory. The full protocol uses CPU execution and records the resource limits of each runtime.

| Families | Validated indexed counts | Full protocol indexed counts |
| --- | --- | --- |
| SIFT, GIST, Deep, GloVe | 100k, 250k | 100k, 250k, 500k, 1M |
| Cohere Wikipedia | 100k, 250k | 100k, 250k, 500k, 600k |

[Archived measurements](../05_comparison/results/RECORDED_EXPERIMENTS.md)

## Source layout

The default source store is `research/data/sources/`, which is ignored by Git. Place files under `<data-dir>/<dataset_id>/source/` using the filenames in the source links. Supply `--data-dir /path/to/sources` to reuse retained originals elsewhere. Copy sources once or use `--download`. For Cohere, the runner acquires only the base shards needed for the requested maximum `N` plus the query shard.

## Source metadata and generated filter labels

The raw benchmark files and the experiment's filter metadata are different inputs. SIFT, GIST, Deep and GloVe HDF5 files provide vector arrays and train/test row splits; they do not provide the study's collection/category labels. The Cohere Parquet rows include source fields such as `_id`, title, text and URL alongside the `emb` vector, but the benchmark does not use those fields as its controlled category filter.

The study creates its own row-aligned Boolean eligibility masks from each indexed vector matrix. A seeded random score creates scattered eligible rows; a seeded projection score creates vector-correlated eligibility. Thresholding the scores produces the requested selectivities. The benchmark can combine the same four masks into category codes for PABP and gives equivalent eligibility to B1–B3. The source HDF5 and Parquet files are read-only inputs; these labels are generated and stored separately as experiment metadata.

The workspace stores raw sources under `project/data/input/raw_dataset/<dataset_id>/source/`. Historical `.npy` eligibility-mask caches are under `project/data/process/<dataset_id>/metadata/{small,medium}/`; their filenames encode distribution, selectivity, seed and a base-prefix hash. They are generated project artifacts, not labels supplied by the raw vector datasets. Historical preparation manifests and Cohere source-row IDs are under `project/data/process/provenance/historical_preparation/`; these are provenance records, not categorical filter labels. All of these data folders are outside the Git repository and can be regenerated from the sources and recorded settings. The active runner writes the masks for each new campaign under that run's `predicates/` folder; see the [reproduction guide](REPRODUCTION_GUIDE.md).

## Input, processing and output

| Stage | Location | Contents |
|---|---|---|
| Input | `project/data/input/raw_dataset/<dataset_id>/source/` | Original HDF5 or Parquet source files and source-verification sidecars. The code reads these as inputs. |
| Process | `project/data/process/<dataset_id>/` | Historical prepared metadata and generated eligibility-mask caches. New experiment masks are generated per campaign. IVF indexes and PABP summaries are built in RAM. |
| Output | `research/05_comparison/results/local_archive/suites/<run-id>/` | Experiment plan, generated predicates, per-case measurements, method summaries, audit and figures. This local-only folder is ignored by Git; curated tables and figures are retained in the tracked result folders. |

The public search API returns up to `k` ranked vector IDs and scores, plus work counters. The command-line interface serializes one query result per JSONL record. A research campaign has a `run-id`; it contains multiple scenarios, and each scenario includes queries and timed repetitions. Campaign outputs therefore include more than the API's top-k response: they also record measured latency, recall, completeness, work and provenance. These records are experiment outputs, not extra columns written into the original dataset.

A run stages one float32 base and query pair for the active family and uses memory-mapped prefix views for the requested counts. Cosine workloads use unit-normalized vectors with inner product. Scenario manifests record source provenance, vector dimensions, metrics and the SHA-256 checksums of the indexed prefix and selected queries. [Storage and resume](../05_comparison/REPRODUCTION_GUIDE.md)

| HDF5 source | Bytes | SHA-256 of the benchmark file |
| --- | ---: | --- |
| SIFT | 525,128,288 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| GIST | 3,844,648,288 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| Deep | 3,848,008,288 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| GloVe | 485,413,888 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |
