# Data brief and progress

The data workspace is `project/data/`, a sibling of the Git repository. Source files, prepared arrays, and verification receipts remain local and are excluded from Git. The [main README](../README.md) defines dataset IDs and file naming; [ATTRIBUTION.md](ATTRIBUTION.md) identifies the original data creators.

## Evaluation plan and current stage

Local development runs on a **MacBook Air with Apple M4 and 16 GB unified memory**. The local stage is a controlled proof of concept: prepare the `small` subset, verify source IDs and predicates, and run B1–B4 on the same queries before scaling the workload. This limits avoidable download and memory costs while checking correctness. The small and medium profiles have been evaluated locally. Further runs can use another environment with sufficient RAM and storage. Runtime availability and capacity must be checked before each run. Cross-host latency values will be reported separately, not pooled as if they came from one machine.

The requested base-vector counts are defined in `configs/profiles.json`:

| Dataset ID | Small: local target | Medium: hosted target | Large: hosted target |
| --- | ---: | ---: | ---: |
| `sift_128` | 100,000 | 500,000 | 1,000,000 |
| `gist_960` | 100,000 | 500,000 | 1,000,000 |
| `deep_96` | 100,000 | 1,000,000 | 5,000,000 |
| `glove_100` | 50,000 | 200,000 | 400,000 |
| `cohere_wikipedia` | 100,000 | 500,000 | 600,000 |

The table records the configured subset sizes. Small and medium have been evaluated locally. The Cohere `simple` configuration lists 646,424 rows in its [official dataset card](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3); the large target is therefore 600,000, leaving room for disjoint query rows. The earlier one-million target cannot be drawn from this same configuration. Prepared base arrays alone are estimated at 0.90 GB, 4.69 GB, and 8.89 GB for small, medium, and large, respectively; queries, indexes, source files, and temporary data add to these figures.

Progress is checked only after the named artifact and validation exist:

- [x] Four ANN-Benchmarks HDF5 sources downloaded and verified; separate Cohere 10,000-vector pilot extract verified.
- [x] **Small:** five families evaluated locally with 20 queries and two repetitions across 56 scenarios per family.
- [x] **Medium:** five families evaluated on the M4 Mac with 10 queries and one repetition across 56 scenarios per family.
- [ ] **Large:** outside the current evaluation scope. Earlier partial run records are retained locally for provenance. Their prepared large arrays and masks were removed to recover disk space.

The Cohere 10,000-vector pilot has no query set or benchmark results. It does not complete the `small` stage. Python HTTPS resolution blocked the initial Cohere stream on the local Mac. The successful first-shard acquisition used curl. The suite now has a bounded Parquet preparation path for all profiles. The small and medium outputs were subsequently prepared and evaluated. Mark a stage complete only after recording the run manifest, filtered ground truth, metrics, and execution environment for every dataset in that stage.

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

At completion of the four-file acquisition, `project/data/` occupied approximately 8.14 GiB on disk. The filesystem reported approximately 34.9 GiB available, above the 25 GiB minimum. No HDF5 subsets or experimental results were produced by that acquisition task.

## Preparation status

| Dataset ID | Small target | Prepared | Metadata masks |
| --- | ---: | --- | ---: |
| `sift_128` | 100,000 | Yes, evaluated with 100,000 base vectors and 100 separate queries | 8/8 |
| `gist_960` | 100,000 | Yes, evaluated | 8/8 |
| `deep_96` | 100,000 | Yes, evaluated | 8/8 |
| `glove_100` | 50,000 | Yes, evaluated | 8/8 |
| `cohere_wikipedia` | 100,000 | Yes, evaluated; separate 10,000-vector pilot also retained | 8/8 |

`scripts/prepare_small.py` now uses the local HDF5 source when present. On another machine without the full file, it can request bounded HTTP byte ranges instead. The local path was verified with SIFT: `base.npy` has shape `(100000, 128)`, `queries.npy` has shape `(100, 128)`, and eight metadata masks were written. The prepared manifest records the source SHA-256 and subset rule. The local benchmark was subsequently executed.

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

## Prepared profile convention

The preparer writes `prepared/`, `prepared_medium/`, and `prepared_large/` for the small, medium, and large profiles. The existing prepared SIFT subset remains compatible. ANN-Benchmarks uses prefixes of the source `train` and `test` arrays. Cohere reserves query rows from pinned shard `simple/0006.parquet` and uses prefixes of shards `0000` through `0005` for the base. The large profile can require transferring all seven Simple English shards in sequence. The preparation retains only selected vectors and IDs and removes each temporary shard after reading it.

## Local evaluation results

The small and medium evaluations cover all five families. The current evaluation is consolidated under `results/small_medium/`, with raw records in the ignored `results/suites/` directories. Earlier partial large-profile results remain available for provenance. Their report briefs record query counts, repetitions, limitations, and independent ground-truth spot checks. The current report scope ends at medium.
