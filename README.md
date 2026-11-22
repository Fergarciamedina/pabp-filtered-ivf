# Predicate-Aware Block Pruning for Filtered IVF Search

PABP divides dense FAISS IVF lists into fixed-size blocks. A Boolean summary records whether each block can contain a vector eligible for the predicate being evaluated. The experiment compares exact pre-filtering (B1), IVF post-filtering (B2), FAISS bitmap filtering (B3), and PABP (B4).

The local data workspace contains four verified ANN-Benchmarks HDF5 sources and prepared small and medium profiles for all five families. The current evaluation focuses on these two profiles. See [data inventory and progress](docs/DATA_STATUS.md), [experimental protocol](docs/EXPERIMENTS.md), [final requirements and status](docs/FINAL_REQUIREMENTS.md), and [attribution and acknowledgments](docs/ATTRIBUTION.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/pabp/search.py` | B1–B4 search methods, IVF construction, and predicate masks |
| `scripts/prepare_small.py` | Data preparation for all three profiles. The original filename keeps legacy commands working. |
| `scripts/run_benchmark.py` | Entry point for one scenario or the experiment suite |
| `scripts/run_suite.py` | Planning, scenario orchestration, resumable output, and export |
| `configs/profiles.json` | Base-vector counts by dataset and profile |
| `configs/experiment.json` | Selectivities, distributions, IVF and search parameters, and timing settings |
| `pabp_experiment.py` | Generated standalone version of the preparation and experiment commands |
| `../data/` | Local sources and prepared subsets, outside Git |
| `results/` | Generated result files, ignored by Git |

## Install

Use Python 3.11. From the repository root:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Plan, prepare, run, and export

Start with `--stage plan` to print the scenarios without reading data. The following commands are intended for the evaluation period. The example selects SIFT on the local Mac.

```bash
python scripts/run_benchmark.py --suite --stage plan --profile small --dataset sift_128
python scripts/run_benchmark.py --suite --stage prepare --profile small --dataset sift_128
python scripts/run_benchmark.py --suite --stage run --profile small --dataset sift_128 --run-id small_sift_m4
python scripts/run_benchmark.py --suite --stage export --run-id small_sift_m4
```

Omit `--dataset` to include all five families. Pass multiple names to `--dataset` or `--profile` to select several workloads. Use `--stage all` to prepare and benchmark one workload at a time. Use the same options and `--run-id` with `--resume` to continue a suite after an interruption. Run `--stage export` on any suite directory with completed scenarios to rebuild the tables without running search.

The default grid evaluates every selectivity and distribution. It changes one search parameter at a time around shared reference settings. Use `--grid full` for all combinations or `--config path/to/settings.json` to override entries from `configs/experiment.json`. See the protocol for scenario counts and metric definitions.

A single scenario is still available:

```bash
python scripts/run_benchmark.py --profile small --dataset sift_128 \
  --distribution random --selectivity 0.1 --nlist 128 --nprobe 8 \
  --block-size 64 --candidate-budget 100 --queries 100 --seed 42
```

## Data and storage

Use `--data-dir` and `--results-dir` to select local or mounted storage. The data directory for each family has this layout:

```text
project/data/<dataset_id>/
├── source/                 Original HDF5 copies or optional pinned Cohere Parquet shards
├── initial_10k/             Cohere pilot only
├── prepared/                Small profile base.npy, queries.npy, and manifest.json
├── prepared_medium/         Medium profile, same file names
├── prepared_large/          Large profile, same file names
└── metadata/<profile>/     Seeded boolean masks for the indexed base rows
```

Array row numbers are the IDs used by the benchmark. Cohere adds `base_source_ids.txt` and `query_source_ids.txt` in matching row order. Preparation records source provenance, dimensions, metric, subset selection, and checksums. A predicate mask filename records distribution, selectivity in basis points, seed, and the first 12 characters of the base SHA-256.

Preparation checks available disk space and the combined data and results size before writing. Defaults are 25 GB reserved, 20 GB of project data and results, and 2 GB of source transfer per dataset and profile. Local HDF5 sources take priority. With no local file, the preparer requests bounded byte ranges. If a server does not support ranges, `--download-hdf5 --max-transfer-gb 4` allows a temporary whole-file download for the selected family. The verified HDF5 files can also be copied to the hosted data directory under `source/`.

Cohere preparation processes the official pinned Parquet shards in batches, keeping one temporary shard on disk at a time. It reads `emb` and `_id`, selects base vectors from the first six shards, and reserves a fixed query prefix in the seventh shard. The same queries can be used for all three sizes. See the data inventory for the pilot and profile counts.

## Colab single-file workflow

Upload `pabp_experiment.py` to Colab. The cell uses an isolated Python 3.11 environment with the dependencies declared inside the script. Run it with `STAGE = "plan"` to inspect the settings. Change `STAGE` to `"prepare"`, `"run"`, or `"all"` when you are ready for evaluation. Colab runtime execution has not yet been verified. See the [uv script guide](https://docs.astral.sh/uv/guides/scripts/).

```python
PROFILE = "medium"
DATASETS = ["sift_128"]
STAGE = "plan"
RUN_ID = "medium_sift_colab"
RESUME = False
DOWNLOAD_HDF5 = False

import subprocess
import sys
from pathlib import Path
from google.colab import drive, files

drive.mount("/content/drive")
runner = Path("pabp_experiment.py")
if not runner.is_file():
    files.upload()
if not runner.is_file():
    raise FileNotFoundError("Upload pabp_experiment.py.")
subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
drive_root = Path("/content/drive/MyDrive")
command = [sys.executable, "-m", "uv", "run", "--python", "3.11", "--script", str(runner),
           "--suite", "--stage", STAGE,
           "--profile", PROFILE, "--dataset", *DATASETS, "--run-id", RUN_ID,
           "--data-dir", str(drive_root / "pabp-data"),
           "--results-dir", str(drive_root / "pabp-results")]
if RESUME:
    command.append("--resume")
if DOWNLOAD_HDF5:
    command.extend(["--download-hdf5", "--max-transfer-gb", "4"])
subprocess.run(command, check=True)
```

Regenerate the standalone file with `python scripts/build_colab_file.py` after changing the modular code or defaults.

## Files to share for analysis

Each suite writes `plan.json`, `suite_summary.csv`, `b3_b4_comparison.csv`, and `analysis.md` under `results/suites/<run_id>/`. Start with these four files. Each scenario also retains `raw.csv`, `summary.csv`, `summary.md`, and `run.json` with the returned IDs, measurements, and provenance. Exact filtered ground truth is stored in the B1 rows of `raw.csv`.

## Local evaluation and figures

Measured outputs are stored under `results/suites/`. The current two-profile evidence is consolidated in `results/small_medium/`. Install `requirements-analysis.txt` for the audit and figure scripts. Use `python scripts/analyze_results.py --suite <suite-dir> --data-dir ../data` to recompute a suite audit and figures. Use `python scripts/compare_scales.py --suites <suite-dir> ... --output <output-dir>` to combine tables and chart the reference settings. `results/small_medium/REPORT_BRIEF.md` records the scope and limitations of the current local measurements. Measured results are ignored by Git and must be preserved separately.
