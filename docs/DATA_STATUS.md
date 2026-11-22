# Local dataset acquisition status

The data workspace is `project/data/`, a sibling of the Git repository. Source HDF5 files and verification receipts remain local and are excluded from Git. The [main README](../README.md) defines dataset IDs, prepared-array layout, metadata naming, and size profiles.

## Downloaded source files

All four requested ANN-Benchmarks files were downloaded over HTTPS, one at a time, on 2026-11-22. They were opened with HDF5, checked for numeric `train` and `test` arrays with the expected dimensions, and sampled for finite values. SHA-256 is a checksum of the complete local file; it is not an upstream-published checksum.

| Dataset ID | Relative path under `project/data/` | Bytes | Training vectors | Test queries | SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| `sift_128` | `sift_128/source/sift-128-euclidean.hdf5` | 525,128,288 | 1,000,000 × 128 | 10,000 × 128 | `dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984` |
| `gist_960` | `gist_960/source/gist-960-euclidean.hdf5` | 3,844,648,288 | 1,000,000 × 960 | 1,000 × 960 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| `deep_96` | `deep_96/source/deep-image-96-angular.hdf5` | 3,848,008,288 | 9,990,000 × 96 | 10,000 × 96 | `a0a44dfe80c58e63860862eeea2d34e62cff958dc3aec14fd65263d1d3c751f8` |
| `glove_100` | `glove_100/source/glove-100-angular.hdf5` | 485,413,888 | 1,183,514 × 100 | 10,000 × 100 | `544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4` |

The Deep and GloVe row counts are the actual HDF5 shapes, rather than the approximate family sizes used in the experimental plan. Every source directory contains `<source-name>.hdf5.verification.json` with its URL, exact byte count, vector shapes and types, HDF5 keys, checksum, and verification time.

To recheck a local file from the repository root, run `python scripts/verify_source_hdf5.py --dataset sift_128`, substituting one of the four dataset IDs. This reads the whole file for its checksum and does not download or run a benchmark. A checksum mismatch against an existing receipt fails validation.

At completion, `project/data/` occupied approximately 8.14 GiB on disk. The filesystem reported approximately 34.9 GiB available, above the 25 GiB minimum. The downloaded files are original sources only; no subsets, metadata masks, or experimental results have been produced by this acquisition task.

## Preparation status

| Dataset ID | Small target | Prepared | Metadata masks |
| --- | ---: | --- | ---: |
| `sift_128` | 100,000 | No | 0/8 |
| `gist_960` | 100,000 | No | 0/8 |
| `deep_96` | 100,000 | No | 0/8 |
| `glove_100` | 50,000 | No | 0/8 |
| `cohere_wikipedia` | 100,000 | Initial 10,000-vector extract only; small profile not prepared | 0/8 |

The existing `scripts/prepare_small.py` reads the HDF5 source URLs through HTTP byte ranges. It does not yet use these local HDF5 copies. Preparing subsets from the local sources requires a separate, explicit preparation step.

## Cohere initial extract

The initial Cohere extract uses the official [Cohere Wikipedia dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3), configuration `simple`, split `train`, revision `ade45fb52bd549f5e8c065636fe4160a43c2af36`. Python HTTPS resolution failed in this environment, so only `simple/0000.parquet` was obtained with `curl` (212,459,650 bytes), processed locally, and removed after validation. This is one shard of the dataset, not the full collection. The script reads only `_id` and `emb` in batches of 128; it never loads document text.

| Local output | Purpose | Actual size |
| --- | --- | ---: |
| `cohere_wikipedia/initial_10k/base.npy` | 10,000 float32 vectors, each 1,024-dimensional and unit-normalized | 40,960,128 bytes |
| `cohere_wikipedia/initial_10k/base_source_ids.txt` | One unique official `_id` per vector, in matching row order | 228,613 bytes |
| `cohere_wikipedia/initial_10k/manifest.json` | Source revision, selection rule, checksums, validation, and process memory | See local file |

The extracted vectors passed shape, finite-value, and unit-norm checks. All 10,000 IDs are unique. Peak process resident memory was **224,477,184 bytes (214.1 MiB)**, measured with `resource.getrusage` during preparation. The vector file's SHA-256 is `8a600d487259f09c9cc36dc3b88266f49c087402575b1578106b9e9c6415ef89`. No query vectors, metadata masks, or benchmarks were generated.

To reproduce this bounded extract from the repository root, first download the single pinned shard, then run the preparer. It refuses source shards larger than 300 MB and requires at least 25 GB of free disk space:

```bash
mkdir -p ../data/_cache/cohere_initial
curl --fail --location --show-error --output ../data/_cache/cohere_initial/0000.parquet \
  https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/resolve/ade45fb52bd549f5e8c065636fe4160a43c2af36/simple/0000.parquet
python scripts/prepare_cohere_initial.py
```

The preparer refuses to overwrite an existing `initial_10k` directory. The shard can be removed after the prepared outputs and manifest are verified. This extract is separate from the planned 100,000-vector `small` profile.
