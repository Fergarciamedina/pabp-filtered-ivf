# Datasets and preparation

The study uses five vector dataset families from different domains. All methods within a scenario use the same base vectors, queries, predicate mask, and filtered ground truth. The published evaluation used synthetic metadata to control selectivity and its relationship with vector structure. Source credits and related references are listed in [ATTRIBUTION.md](ATTRIBUTION.md).

```mermaid
flowchart LR
    SOURCE["Real source vectors"] --> BASE["Base subset"]
    SOURCE --> QUERIES["Separate queries"]
    BASE --> MASK["Synthetic eligibility mask"]
    BASE --> SEARCH["B1–B4 comparison"]
    QUERIES --> SEARCH
    MASK --> SEARCH
```

| Dataset ID | Content | Dimensions | Source base / query rows | Metric | Source |
| --- | --- | ---: | ---: | --- | --- |
| `sift_128` | Image local descriptors | 128 | 1,000,000 / 10,000 | Squared L2 | [ANN-Benchmarks SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | Image descriptors | 960 | 1,000,000 / 1,000 | Squared L2 | [ANN-Benchmarks GIST](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | Learned image descriptors | 96 | 9,990,000 / 10,000 | Cosine using normalized inner product | [ANN-Benchmarks Deep](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | GloVe Twitter word embeddings | 100 | 1,183,514 / 10,000 | Cosine using normalized inner product | [ANN-Benchmarks GloVe](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | Simple English Wikipedia text embeddings | 1,024 | 600,000 / 46,424 | Cosine using normalized inner product | [Cohere Wikipedia dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) |

For Cohere, the pinned Simple English configuration contains 646,424 rows in one source split. The division in the table reserves the last shard for queries.

## Why use subsets

The project started on an Apple M4 MacBook Air with 16 GB of unified memory and limited disk space. Besides the vectors, a run needs memory for the FAISS IVF index, training batches, copied list IDs, eligibility masks, PABP summaries, and temporary scoring buffers. Starting with smaller subsets made development and correctness testing feasible.

Subsets also provide a controlled scaling variable. Each family uses prefixes of the same source order. The first 100,000 rows remain the same when the workload grows to 250,000, 500,000, or 1,000,000 rows. Query IDs and the timing protocol remain fixed. This design exposes changes in build cost, search work, recall, and latency as the indexed collection grows.

| Dataset | Historical mask PABP, small / medium | Earlier categorical PABP, local | Current prefix validation, local | Full prefix protocol |
| --- | --- | --- | --- | --- |
| SIFT | 100k / 500k | 100k, 1M | 100k, 250k | 100k, 250k, 500k, 1M |
| GIST | 100k / 500k | 100k | 100k, 250k | 100k, 250k, 500k, 1M |
| Deep | 100k / 1M | 100k, 1M | 100k, 250k | 100k, 250k, 500k, 1M |
| GloVe | 50k / 200k | 50k, 1M | 100k, 250k | 100k, 250k, 500k, 1M |
| Cohere | 100k / 500k | 100k | 100k, 250k | 100k, 250k, 500k, 600k |

The full prefix protocol is planned for Colab. The local validation used four queries and two timed repetitions per size. The full protocol specifies 100 queries and three repetitions. For historical timing settings and implementation details, see [results](RESULTS.md).

## Source acquisition and storage

For HDF5 sources, download the relevant file using the links above and place it at `data/<dataset_id>/source/` using the original filename. The scaling runner can also acquire missing originals with `--download`. Cohere preparation reads the `emb` and `_id` fields of pinned `simple`-configuration Parquet shards, one shard at a time. It selects base rows from the initial shards and separate query rows from the last shard. Cohere's `simple` source contains 646,424 rows, so the prefix protocol permits up to 600,000 base rows and keeps queries separate. [Dataset card](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3)

The four downloaded HDF5 source files used in the study were verified by opening their arrays, checking dimensions, sampling finite values, and calculating local SHA-256 checksums. These checksums identify the local files and are not publisher checksums.

| Dataset | Source bytes | Training rows | Query rows | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| SIFT | 525,128,288 | 1,000,000 | 10,000 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| GIST | 3,844,648,288 | 1,000,000 | 1,000 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| Deep | 3,848,008,288 | 9,990,000 | 10,000 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| GloVe | 485,413,888 | 1,183,514 | 10,000 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |

The prefix workflow retains the source files and stages normalized float32 arrays only for the active family. It stages as many rows as the largest pending size needs and passes memory-mapped views of the first `N` rows to the runner. The temporary arrays are removed when the family finishes. If interrupted, the runner can reconstruct the arrays from the same originals and verify their checksums before resuming. With `--download`, missing files are fetched once into the source store. Cohere shards are parts of one pinned source and are fetched only as needed.

On the Mac, 5.63 GB of regenerated subset arrays were removed after checking source availability and preserving preparation manifests and Cohere source IDs. Original sources, eligibility masks, and measured outputs were retained. The largest single staged base array in the full protocol is 3.84 GB for GIST. Cohere's 600,000-row array is about 2.46 GB. These are file sizes before index, metadata, and workspace overhead.
