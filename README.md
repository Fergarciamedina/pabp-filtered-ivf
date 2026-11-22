# Predicate-Aware Block Pruning for Filtered IVF Search

Predicate-Aware Block Pruning (PABP) adds conservative categorical-presence summaries to fixed-size blocks within FAISS IVF lists. A filtered query skips a block only when its summary proves that no contained vector is eligible. The experiment compares exact pre-filtering (B1), fixed-budget IVF post-filtering (B2), FAISS `IDSelectorBitmap` filtering (B3), and PABP (B4) using identical vectors, queries, predicates, and search settings.

The four methods and the single-scenario runner are implemented. Four ANN-Benchmarks HDF5 sources have been downloaded and verified locally. A separate initial extract of 10,000 Cohere Wikipedia embeddings has also been prepared. No approved real-data benchmark result is included yet. Local synthetic checks verify execution and B3/B4 result agreement; they are not research findings. [Data progress](docs/DATA_STATUS.md) and [source attribution](docs/ATTRIBUTION.md) are tracked explicitly.

## Repository and data boundaries

```text
project/
├── pabp-filtered-ivf/             Git repository: code and documentation
│   ├── README.md                  Sole file named README.md
│   ├── configs/profiles.json      Planned vector counts by profile
│   ├── docs/ATTRIBUTION.md        Algorithm, dataset, and software credit
│   ├── docs/DATA_STATUS.md        Data brief and stage checklist
│   ├── docs/EXPERIMENTS.md        Evaluation protocol and metric definitions
│   ├── pabp_experiment.py         Standalone runner for Colab
│   ├── requirements.txt           Pinned Python dependencies
│   ├── scripts/                   Preparation, source verification, execution, and summarization commands
│   ├── src/pabp/                  Modular search implementation
│   └── results/                   Generated results; ignored by Git
└── data/                          Local dataset workspace; outside Git
```

Dataset bytes, metadata masks, caches, and indexes never belong in Git. The repository includes instructions and manifests so another machine can recreate them. `results/` contains measured outputs and is ignored by Git until results are reviewed for publication. The four downloaded source files are listed with exact sizes, shapes, and SHA-256 checksums in [DATA_STATUS.md](docs/DATA_STATUS.md).

## What the small profile means

The **small** profile is an exact, fixed subset size per family, not a statement about the original dataset size or an accuracy category. It uses the first `N` base vectors in source order and the first 100 separate source queries. For Cohere, which has one streamed split, the next 100 rows after the base subset become disjoint queries. All search methods use those same 100 queries.

| Dataset ID | Small base vectors | Dimensions | Metric | Approximate base array size | Small-profile source |
| --- | ---: | ---: | --- | ---: | --- |
| `sift_128` | 100,000 | 128 | squared L2 | 51.2 MB | [ANN-Benchmarks SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5) |
| `gist_960` | 100,000 | 960 | squared L2 | 384.0 MB | [ANN-Benchmarks GIST](https://ann-benchmarks.com/gist-960-euclidean.hdf5) |
| `deep_96` | 100,000 | 96 | cosine via normalized inner product | 38.4 MB | [ANN-Benchmarks Deep](https://ann-benchmarks.com/deep-image-96-angular.hdf5) |
| `glove_100` | 50,000 | 100 | cosine via normalized inner product | 20.0 MB | [ANN-Benchmarks GloVe Twitter](https://ann-benchmarks.com/glove-100-angular.hdf5) |
| `cohere_wikipedia` | 100,000 | 1024 | cosine via normalized inner product | 409.6 MB | [Cohere Wikipedia, Simple English](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3) |

The five base arrays total approximately **903.2 MB** in float32 before `.npy` headers, queries, metadata, indexes, and results. These are calculated storage estimates, not measured download sizes. The four downloaded HDF5 source files are much larger. The small-profile preparer uses a local HDF5 copy when present and otherwise requests bounded byte ranges from the source URL. Cohere uses a pinned dataset revision and streaming for the planned small profile. Source identity and checksums are recorded when available.

Only the small profile is configured for local preparation now. Full HDF5 source downloads do not create any prepared size profile. `medium` and `large` remain in `configs/profiles.json` as hosted-environment plans; the preparation command never builds them. The local proof-of-concept stage uses a 16 GB Apple M4 MacBook Air, and the stage checklist is in [DATA_STATUS.md](docs/DATA_STATUS.md).

## Dataset directory contract

```text
project/data/<dataset_id>/
├── source/                  Downloaded ANN-Benchmarks HDF5 sources; four families only
│   ├── <source-name>.hdf5
│   └── <source-name>.hdf5.verification.json
├── initial_10k/             Cohere only: separate, verified initial extract
│   ├── base.npy             10,000 float32 vectors with 1,024 dimensions
│   ├── base_source_ids.txt  One original source ID per vector
│   └── manifest.json        Source revision, checksums, and measured memory
├── prepared/                Created by a separate preparation step
│   ├── base.npy              float32 array, shape (N, d)
│   ├── queries.npy           float32 array, shape (100, d)
│   ├── manifest.json         source, subset rule, dimensions, metric, checksums
│   ├── base_source_ids.txt   Cohere only: one original ID per base row
│   └── query_source_ids.txt  Cohere only: one original ID per query row
└── metadata/small/
    └── <distribution>_s<bp>bp_seed42_base<hash12>.npy
```

`<dataset_id>` must match the table exactly. `N` is the small-profile count; `d` is the verified source dimension. HDF5 vector ID `i` means row `i` of `base.npy`. Cohere vector ID `i` means prepared row `i`, with its original dataset ID in `base_source_ids.txt`. The first `N` source rows are retained without shuffling, allowing later size profiles to reuse a stable prefix. Queries never appear in the indexed base subset. Cohere's `initial_10k/` is an independently prepared 10,000-vector extract; it has no queries or metadata and does not count as the 100,000-vector `small` profile. Its acquisition and resource measurements are recorded in [DATA_STATUS.md](docs/DATA_STATUS.md).

Metadata files contain boolean eligibility masks with one value per base vector. The filename includes distribution (`random` or `correlated`), selectivity in basis points (`s5000bp` = 50%, `s1000bp` = 10%, `s0100bp` = 1%, `s0010bp` = 0.1%), seed, and the first 12 characters of the prepared base-file SHA-256. Eight masks are created per dataset: four selectivities times two distributions. Random masks choose exactly the requested count with seed 42. Correlated masks select vectors by a seeded projection in vector space, independent of IVF `nlist`; therefore the same metadata can be reused across index configurations. Neither distribution represents native dataset attributes.

Each `manifest.json` records source URL or repository revision, source selection rule, actual counts and dimension, distance metric, normalization, and SHA-256 checksums for prepared arrays. Local HDF5 preparation also records the complete source checksum. Remote byte-range preparation records source size, ETag, last-modified value, byte count, and request count; it cannot provide a complete source checksum. Cohere records the pinned revision, configuration, split, and source-ID file checksums. A manifest describes preparation; it does not contain experimental results.

Preparation validates array shape, dtype, finite values, and unit norm for cosine workloads before publishing a `prepared/` directory. Partial writes remain in `prepared.partial/` for inspection and are never presented as valid data. Existing prepared files and user files are not overwritten. The preparer checks that combined local data and results stay below **20 GB** and that at least **25 GB** remain free before each family. Datasets are processed sequentially. It creates no additional full HDF5 archive; the Cohere streaming cache is placed under the data root and removed only after successful verification.

The four local HDF5 source files can be checked independently with `python scripts/verify_source_hdf5.py --dataset <dataset_id>`. This verifies source integrity only; it does not prepare a subset or execute a benchmark. Their validation results and current preparation state are recorded in [DATA_STATUS.md](docs/DATA_STATUS.md).

## Prepare only small subsets

Use Python 3.11. From the Git repository root:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_small.py --dataset all --queries 100
```

`--dataset all` processes SIFT, GIST, Deep, GloVe, and Cohere one at a time. A single family can be retried with `--dataset sift_128` (or another registered ID). It never requests medium or large data. The four locally verified HDF5 files are used without another download. On a machine without those files, the bounded range reader refuses a server that does not support byte ranges. See [DATA_STATUS.md](docs/DATA_STATUS.md) for verified progress and the separate Cohere pilot extract.

## Run one controlled comparison

```bash
python scripts/run_benchmark.py --profile small --dataset sift_128 --metric l2 \
  --distribution random --selectivity 0.1 --nlist 128 --nprobe 8 \
  --block-size 64 --candidate-budget 100 --queries 100 --seed 42
```

One invocation executes B1–B4 on the same 100 queries and saved predicate mask. The exact eligible nearest neighbors from B1 provide ground truth for filtered Recall@10. Change `--metric` to `ip` for normalized Deep, GloVe, or Cohere vectors. Repeat across all four selectivities and both metadata distributions. The current runner handles one configuration per invocation; a complete automated parameter grid is still pending.

Each run writes `results/<profile>/<dataset_id>/<run_id>/raw.csv`, `summary.csv`, `summary.md`, and `run.json`. `raw.csv` has one row per query and method, with returned IDs, Recall@10, completeness, latency, IDs examined, and blocks skipped. `summary.csv` and `summary.md` aggregate by method and configuration. `run.json` records parameters, build times, memory estimates, environment, and data provenance. The metric definitions and limitations are in [EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Move the same experiment to Colab

`pabp_experiment.py` is a readable single-file build of the modular runner. Upload it to Colab, install the versions in `requirements.txt`, mount Drive, and pass `--data-dir` and `--results-dir` pointing to mounted storage. The same prepared `.npy` arrays and metadata layout work on either machine. Keep dataset arrays and results on Drive, not in Git. The standalone file is regenerated with `python scripts/build_colab_file.py` after source changes. Colab execution has not yet been validated in a live runtime.

The following Colab cell accepts one dataset and configuration, then executes all four methods. Upload `pabp_experiment.py` when prompted. Place prepared data under `MyDrive/pabp-data/<dataset_id>/prepared/` first; this cell does not download an oversized source file.

```python
# @title Compare B1, B2, B3, and PABP
PROFILE = "small"  # @param ["small", "medium", "large"]
DATASET = "sift_128"  # @param ["sift_128", "gist_960", "deep_96", "glove_100", "cohere_wikipedia"]
DISTRIBUTION = "random"  # @param ["random", "correlated"]
SELECTIVITY = 0.1  # @param {type:"number"}

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from google.colab import drive, files

drive.mount("/content/drive")
os.chdir("/content")
if not Path("pabp_experiment.py").exists():
    files.upload()
subprocess.run([sys.executable, "-m", "pip", "install", "numpy==1.26.4",
                "faiss-cpu==1.8.0", "h5py==3.11.0"], check=True)
metric = "l2" if DATASET in ("sift_128", "gist_960") else "ip"
run_id = datetime.now(timezone.utc).strftime("colab_%Y%m%dT%H%M%SZ")
data_dir = Path("/content/drive/MyDrive/pabp-data")
results_dir = Path("/content/drive/MyDrive/pabp-results")
subprocess.run([sys.executable, "pabp_experiment.py", "--profile", PROFILE,
                "--dataset", DATASET, "--metric", metric,
                "--distribution", DISTRIBUTION, "--selectivity", str(SELECTIVITY),
                "--data-dir", str(data_dir), "--results-dir", str(results_dir),
                "--run-id", run_id, "--queries", "100"], check=True)
result_dir = results_dir / PROFILE / DATASET / run_id
print((result_dir / "summary.md").read_text())
print("Result directory:", result_dir)
```
