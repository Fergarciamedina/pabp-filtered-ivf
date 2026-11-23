# Datasets and indexed counts

All experiments use precomputed source vectors. Filter metadata are generated with fixed seeds to control selectivity and its association with vector structure. [Experimental protocol](EXPERIMENTS.md) · [Dataset credits](ATTRIBUTION.md)

| Dataset ID | Content | Dimensions | Source base / query rows | Metric and source |
| --- | --- | ---: | ---: | --- |
| `sift_128` | Local image feature descriptors | 128 | 1,000,000 / 10,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | Global image descriptors | 960 | 1,000,000 / 1,000 | Squared L2 · [HDF5](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | Learned image descriptors | 96 | 9,990,000 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | GloVe Twitter word embeddings | 100 | 1,183,514 / 10,000 | Cosine · [HDF5](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | Simple English Wikipedia text embeddings | 1,024 | 600,000 / 46,424 | Cosine · [Pinned Parquet source](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/tree/ade45fb52bd549f5e8c065636fe4160a43c2af36/simple) |

Cohere's pinned `simple` split contains 646,424 rows. Shards `0000`–`0005` supply indexed vectors, and shard `0006` supplies held-out queries. The converter reads `emb` in batches and checks the associated `_id` values for uniqueness. ANN-Benchmarks files supply indexed vectors from `train` and held-out queries from `test`.

## Subset design

```mermaid
flowchart LR
    SOURCE["Pinned source order"] --> BASE["Indexed prefix of N vectors"]
    SOURCE --> QUERY["Fixed held-out query set"]
    BASE --> SEARCH["B1–B4 comparison"]
    QUERY --> SEARCH
```

Nested source prefixes hold dataset identity and row order constant as `N` grows. For example, the 250k prefix contains the same first 100k rows used by the 100k experiment. Holding queries and the measurement protocol constant lets the study examine changes in recall, search work, latency and index cost as more vectors are indexed.

Subsets also bound the memory needed for input arrays, IVF storage and training, copied IDs, categorical metadata, PABP summaries and scoring buffers. Local validation ran on an Apple M4 CPU with 16 GB unified memory. The full protocol uses CPU execution and records the resource limits of each runtime.

| Families | Validated indexed counts | Full protocol indexed counts |
| --- | --- | --- |
| SIFT, GIST, Deep, GloVe | 100k, 250k | 100k, 250k, 500k, 1M |
| Cohere Wikipedia | 100k, 250k | 100k, 250k, 500k, 600k |

[Measurement status](RESULTS.md)

## Source layout

Place files under `<data-dir>/<dataset_id>/source/` using the filenames in the source links. Copy sources once or use `--download`. For Cohere, the runner acquires only the base shards needed for the requested maximum `N` plus the query shard.

A run stages one float32 base and query pair for the active family and uses memory-mapped prefix views for the requested counts. Cosine workloads use unit-normalized vectors with inner product. Scenario manifests record source provenance, vector dimensions, metrics and the SHA-256 checksums of the indexed prefix and selected queries. [Storage and resume](REPRODUCIBILITY.md)

| HDF5 source | Bytes | SHA-256 of the benchmark file |
| --- | ---: | --- |
| SIFT | 525,128,288 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| GIST | 3,844,648,288 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| Deep | 3,848,008,288 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| GloVe | 485,413,888 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |
