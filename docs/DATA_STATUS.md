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

| Dataset ID | Content | Dimensions | Metric | Source |
| --- | --- | ---: | --- | --- |
| `sift_128` | Image local descriptors | 128 | Squared L2 | [ANN-Benchmarks SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | Image descriptors | 960 | Squared L2 | [ANN-Benchmarks GIST](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | Learned image descriptors | 96 | Cosine using normalized inner product | [ANN-Benchmarks Deep](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | GloVe Twitter word embeddings | 100 | Cosine using normalized inner product | [ANN-Benchmarks GloVe](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | Simple English Wikipedia text embeddings | 1,024 | Cosine using normalized inner product | [Cohere Wikipedia dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) |

## Profile sizes and evaluation status

| Dataset | Small base vectors | Medium base vectors | Original large preset | Scale target |
| --- | ---: | ---: | ---: | ---: |
| SIFT | 100,000 | 500,000 | 1,000,000 | 1,000,000 |
| GIST | 100,000 | 500,000 | 1,000,000 | 1,000,000 |
| Deep | 100,000 | 1,000,000 | 5,000,000 | 1,000,000 |
| GloVe | 50,000 | 200,000 | 400,000 | 1,000,000 |
| Cohere | 100,000 | 500,000 | 600,000 | 600,000 |

- [x] Small evaluation across five families, using 20 queries and two repetitions per scenario.
- [x] Medium evaluation across five families, using 10 queries and one repetition per scenario.
- [x] Categorical small evaluation across all five families.
- [ ] Categorical scale evaluation. SIFT, Deep, and GloVe finished at one million vectors. GIST and Cohere are pending at their target sizes. [Reproduction workflow](REPRODUCIBILITY.md).

The published runs contain 560 scenarios. The small and medium runs have different query sample sizes and repetition counts. Their timing and tail-latency estimates should be interpreted accordingly. See [RESULTS.md](../results_published/RESULTS.md).

## Source acquisition and storage

For HDF5 sources, download the relevant file using the links above and place it at `data/<dataset_id>/source/` using the original filename. The preparation command can alternatively use bounded HTTP ranges. Cohere preparation reads the `emb` and `_id` fields of pinned `simple`-configuration Parquet shards, one shard at a time. It selects base rows from the initial shards and separate query rows from the last shard. Cohere's `simple` source contains 646,424 rows, so the large profile selects 600,000 base rows and keeps queries separate. [Dataset card](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3)

The four downloaded HDF5 source files used in the study were verified by opening their arrays, checking dimensions, sampling finite values, and calculating local SHA-256 checksums. These checksums identify the local files and are not publisher checksums.

| Dataset | Source bytes | Training rows | Query rows | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| SIFT | 525,128,288 | 1,000,000 | 10,000 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| GIST | 3,844,648,288 | 1,000,000 | 1,000 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| Deep | 3,848,008,288 | 9,990,000 | 10,000 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| GloVe | 485,413,888 | 1,183,514 | 10,000 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |

Prepared vectors are stored in memory-mapped `base.npy` and `queries.npy` arrays, with a manifest containing source identity and checksums. Cohere also retains source IDs. Synthetic eligibility masks use the configured seed and are associated with a base-array checksum. The first N HDF5 training rows and the first Q HDF5 test rows are used for a given profile. Filtering ground truth is computed separately for each predicate.

Approximate float32 base-array sizes for all five families are 0.90 GB, 4.69 GB, and 8.89 GB for small, medium, and the original large preset respectively. The scale targets require 7.59 GB for base arrays across all five families. Source files, query arrays, indexes, metadata, and temporary files add to these values. The README describes how to select a profile and configure storage limits.
