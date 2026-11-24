# Datasets and indexed counts

All experiments use precomputed source vectors. Filter metadata are generated with fixed seeds to control selectivity and its association with vector structure. [Experimental protocol](EXPERIMENTS.md) · [Dataset credits](ATTRIBUTION.md)

| Dataset ID | Content | Dimensions | Source base / query rows | Metric and source |
| --- | --- | ---: | ---: | --- |
| `sift_128` | Local image feature descriptors | 128 | 1,000,000 / 10,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | Global image descriptors | 960 | 1,000,000 / 1,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | Learned image descriptors | 96 | 9,990,000 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | GloVe Twitter word embeddings | 100 | 1,183,514 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | Simple English Wikipedia text embeddings | 1,024 | 600,000 / 46,424 | Cosine · [Pinned Parquet source](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/tree/ade45fb52bd549f5e8c065636fe4160a43c2af36/simple) |

## What the vectors represent

Each dataset supplies precomputed vectors. The project trains IVF centroids on the supplied vectors and evaluates filtered retrieval in the original embedding space.

| Family | Source material and representation | What similarity compares |
| --- | --- | --- |
| SIFT | Handcrafted 128-D descriptors of **local keypoints in images** from the TEXMEX SIFT benchmark. ANN-Benchmarks reads the published base and query files. [SIFT method](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Local visual patterns around keypoints |
| GIST | Handcrafted 960-D **global image descriptors** from the TEXMEX GIST benchmark, distributed as base and query vectors. [GIST method](https://doi.org/10.1023/A%3A1011139631724) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Overall image or scene structure |
| Deep | Learned **image embeddings** from the Deep1B `deep10M.fvecs` sample. The Deep1B team used GoogLeNet features compressed to 96 dimensions with PCA. ANN-Benchmarks splits the sample into base and query vectors. [Deep1B source](https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Image feature similarity in a learned space |
| GloVe | A 100-D embedding per **token** from Stanford's Twitter 27B GloVe release. The ANN-Benchmarks loader retains vector coordinates and drops the token strings. [GloVe paper](https://aclanthology.org/D14-1162/) · [ANN-Benchmarks dataset loader](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | Tokens with similar aggregate usage contexts |
| Cohere Wikipedia | A 1,024-D Cohere Embed V3 vector per **text passage** from the November 2023 Simple English Wikipedia snapshot. Its Parquet records include source ID, title, text and URL. [Cohere dataset card](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) | Contextual similarity between text passages |

The four HDF5 files used in this study identify query vectors by row within `test`. They lack the original image or token for a specific query row. The Cohere records include text and titles, which allows the worked example below. The families span local handcrafted features, global handcrafted features, learned image features, token embeddings and passage embeddings. The same benchmark probes PABP across these different dimensions and vector distributions. The filter labels in the experiments are generated independently of the source's domain labels, either randomly or by projection onto the vectors. [Predicate design](EXPERIMENTS.md#why-two-metadata-distributions)

## Indexed base, queries and validation

The protocol uses two source partitions per family. It reserves the query partition for evaluation so every query is held out from the indexed base and the IVF training sample. The word *validation* refers to the shorter 560-scenario run on those held-out queries. The experiment sweeps the configured values and reports their results.

| Role | SIFT, GIST, Deep and GloVe | Cohere Simple English Wikipedia |
| --- | --- | --- |
| Indexed base | First `N` rows from the HDF5 array named `train` | First `N` embeddings in shard order from `0000` to `0005` |
| IVF training | Seeded sample from the indexed base. At `nlist=128`, this uses 10,000 rows in the validated sizes. | Same rule applied to the Cohere base |
| Held-out queries | Rows 0–3 of HDF5 `test` in the completed local run | Rows 0–3 from the `emb` column of shard `0006` |
| Planned full campaign | First 100 queries from the same held-out source | First 100 queries from the same held-out shard |

Cohere's publisher calls the packaged `simple` split `train`. The project assigns base and query roles by shard inside that split. The converter checks `_id` values for uniqueness across the selected base and queries. This check operates on passage records. [Exact selections and checksums](EXPERIMENTS.md#query-inputs-and-selection)

## Real query example

Cohere query 0 is the embedding of a Simple English Wikipedia passage introducing a commercial bank in Argentina's Entre Ríos province. Its title is **Banco Entre Ríos** and its source ID is `20231101.simple_944668_0`. The search receives the 1,024-D passage vector. It ranks eligible passages by cosine similarity after the experiment's synthetic filter selects the eligible rows. [Source article](https://simple.wikipedia.org/wiki/Banco_Entre_R%C3%ADos) · [Raw result mapped to source titles](../results/scalability_validation/cohere_query_0_neighbors.csv)

In the 250k-vector, 1%-selectivity random scenario, PABP's first hit was a passage about *Aarberg District*. One of its ten results was from *World Bank Group*. These are nearest eligible vectors under the measured embedding metric and filter. Benchmark Recall@10 measures agreement with exact filtered retrieval under that metric. Query rows 1 and 2 are further passages from *Banco Entre Ríos*, and query row 3 is a passage introducing *Ernest Mandel*. The four validation queries therefore come from two article titles. [Results and metrics](RESULTS.md)

## Why the base uses nested subsets

Nested source prefixes hold dataset identity and row order constant as `N` grows. For example, the 250k prefix contains the same first 100k rows used by the 100k experiment. Holding queries and the measurement protocol constant lets the study examine changes in recall, search work, latency and index cost as more vectors are indexed.

Subsets also bound the memory needed for input arrays, IVF storage and training, copied IDs, categorical metadata, PABP summaries and scoring buffers. Local validation ran on an Apple M4 CPU with 16 GB unified memory. The full protocol uses CPU execution and records the resource limits of each runtime.

| Families | Validated indexed counts | Full protocol indexed counts |
| --- | --- | --- |
| SIFT, GIST, Deep, GloVe | 100k, 250k | 100k, 250k, 500k, 1M |
| Cohere Wikipedia | 100k, 250k | 100k, 250k, 500k, 600k |

[Hardware budget by family and size](DESIGN_RATIONALE.md#dataset-scale-and-hardware-budget) · [Measurement status](RESULTS.md)

## Source layout

Place files under `<data-dir>/<dataset_id>/source/` using the filenames in the source links. Copy sources once or use `--download`. For Cohere, the runner acquires only the base shards needed for the requested maximum `N` plus the query shard.

A run stages one float32 base and query pair for the active family and uses memory-mapped prefix views for the requested counts. Cosine workloads use unit-normalized vectors with inner product. Scenario manifests record source provenance, vector dimensions, metrics and the SHA-256 checksums of the indexed prefix and selected queries. [Storage and resume](REPRODUCIBILITY.md)

| HDF5 source | Bytes | SHA-256 of the benchmark file |
| --- | ---: | --- |
| SIFT | 525,128,288 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| GIST | 3,844,648,288 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| Deep | 3,848,008,288 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| GloVe | 485,413,888 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |
