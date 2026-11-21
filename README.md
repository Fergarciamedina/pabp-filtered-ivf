# Predicate-Aware Block Pruning for Filtered IVF Search

Predicate-Aware Block Pruning (PABP) studies whether categorical metadata summaries can reduce work during filtered search over dense IVF indexes. Each inverted list is divided into fixed-size blocks. A block is skipped only when its summary proves that it contains no vector satisfying the query predicate.

## Project status

The four search methods, a single-scenario benchmark runner, and a result summarizer are implemented. The repository does not contain real datasets or measured research results. A synthetic smoke check is useful for correctness, but it is not evidence about the performance of the approved dataset families. See [the experiment protocol](docs/EXPERIMENTS.md) for controls and remaining work.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/pabp/` | Python implementations of IVF construction, three baselines, and PABP |
| `pabp_experiment.py` | Standalone, single-file version of the complete HDF5 experiment for Colab |
| `configs/profiles.json` | Target vector counts for small, medium, and large runs |
| `scripts/run_benchmark.py` | Run B1–B4 for one dataset, profile, predicate, and search configuration |
| `scripts/prepare_hdf5.py` | Extract a bounded subset from a local ANN-Benchmarks HDF5 file |
| `scripts/summarize.py` | Convert measured per-query CSV into `summary.csv` and `summary.md` |
| `scripts/build_colab_file.py` | Regenerate `pabp_experiment.py` after changing the modular source |
| `docs/EXPERIMENTS.md` | Method, evaluation protocol, and completion criteria |
| `requirements.txt` | Pinned CPU dependencies tested on Python 3.11 for macOS arm64 |
| `../data/` | Local raw and prepared datasets, outside the Git repository |
| `results/` | Local indexes, per-query measurements, summaries, and figures, excluded from Git |

The local dataset directory is `project/data/`, alongside this repository. The `results/` directory is created by the workflow when needed and excluded from Git. Earlier planning notes and submitted artifacts are retained outside the repository in `project_archive/`.

Keep one dataset family at a time under `../data/<dataset_id>/`, with `source/` for downloaded files and `prepared/` for the selected vectors, queries, and provenance manifest. Results follow `results/<profile>/<dataset_id>/<run_id>/`. Every per-query record identifies its search method; separate method folders would duplicate data and make paired comparisons harder. See [the data and execution plan](docs/EXPERIMENTS.md#data-and-execution-plan).

## Workflow

1. **Prepare data:** obtain an approved dataset subset, record its source and checksum, and assign stable vector IDs.
2. **Generate predicates:** create reproducible random and vector-correlated categorical labels at each selectivity.
3. **Build search structures:** construct one IVF index and the block summaries used by PABP.
4. **Run comparisons:** evaluate exact pre-filtering, fixed-budget IVF post-filtering, FAISS bitmap filtering, and PABP on identical inputs.
5. **Analyze results:** retain per-query outputs and report quality, latency, search work, build time, and memory cost.

Each stage must validate its output before the next stage consumes it. No stage is marked complete solely by the presence of a directory.

## Environment

The implementation targets Python 3.11 on a CPU. Install dependencies from the repository root:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Prepare `../data/<dataset_id>/prepared/base.npy` and `queries.npy` as separate two-dimensional float32 arrays. Their columns must have the same dimension. Use L2 for SIFT and GIST; use `ip` only for datasets whose vectors and queries have been normalized for cosine search. Record the source and preprocessing in `manifest.json`. For an ANN-Benchmarks HDF5 source already available on disk, extract only the required profile subset:

```bash
python scripts/prepare_hdf5.py --source path/to/sift-128-euclidean.hdf5 \
  --source-url https://ann-benchmarks.com/sift-128-euclidean.hdf5 \
  --dataset sift_128 --vectors 100000 --queries 100 --metric l2
```

This limits the prepared copy, but the source HDF5 file itself must first be obtained. For SIFT, GIST, Deep, and GloVe, the benchmark command can download the registered ANN-Benchmarks HDF5 source automatically with `--download`. The source file is downloaded in full before subset extraction; use `--remove-source-after-prep` to discard it after checksum-verified preparation. Cohere Wikipedia has no HDF5 downloader in this version and requires separately prepared arrays.

For one measured scenario, run:

```bash
python scripts/run_benchmark.py --profile small --dataset sift_128 --metric l2 \
  --distribution random --selectivity 0.1 --nlist 128 --nprobe 8 \
  --block-size 64 --candidate-budget 100 --queries 20
```

The command writes `raw.csv`, `summary.csv`, `summary.md`, and `run.json` below `results/small/sift_128/<run_id>/`. Set `PABP_DATA_DIR` and `PABP_RESULTS_DIR` to use mounted cloud storage in Colab. It executes B1, B2, B3, and PABP on the same queries and metadata assignment in one invocation. It currently handles one scenario per invocation; an automated full parameter grid and the Cohere streaming preparer remain to be implemented. The current prototype reports a Python block-structure memory estimate and process peak RSS, but not isolated native FAISS memory overhead.

## One Colab cell

Upload only `pabp_experiment.py` when prompted by the cell below. The code and result tables are small; the dataset stays on Google Drive. Set the inputs at the top and run the cell. For the four registered HDF5 families, `DOWNLOAD = True` obtains the source automatically if prepared arrays are absent. The complete source file may be several gigabytes even for a small profile. `REMOVE_SOURCE = True` removes that downloaded source after extraction, leaving the prepared subset on Drive.

```python
# @title Run all four search methods
PROFILE = "small"  # @param ["small", "medium", "large"]
DATASET = "sift_128"  # @param ["sift_128", "gist_960", "deep_96", "glove_100", "cohere_wikipedia"]
DISTRIBUTION = "random"  # @param ["random", "correlated"]
SELECTIVITY = 0.1  # @param {type:"number"}
DOWNLOAD = True  # @param {type:"boolean"}
REMOVE_SOURCE = True  # @param {type:"boolean"}

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from google.colab import drive, files

drive.mount("/content/drive")
os.chdir("/content")
if not Path("pabp_experiment.py").exists():
    files.upload()  # Select pabp_experiment.py from the repository.
subprocess.run([sys.executable, "-m", "pip", "install", "numpy==1.26.4", "faiss-cpu==1.8.0", "h5py==3.11.0", "packaging==24.2"], check=True)

metric = "l2" if DATASET in ("sift_128", "gist_960") else "ip"
if DATASET == "cohere_wikipedia" and DOWNLOAD:
    raise ValueError("Prepare Cohere vectors separately; streaming preparation is not implemented yet")
run_id = datetime.now(timezone.utc).strftime("colab_%Y%m%dT%H%M%SZ")
data_dir = Path("/content/drive/MyDrive/pabp-data")
results_dir = Path("/content/drive/MyDrive/pabp-results")
command = [sys.executable, "pabp_experiment.py", "--profile", PROFILE,
           "--dataset", DATASET, "--metric", metric, "--distribution", DISTRIBUTION,
           "--selectivity", str(SELECTIVITY), "--run-id", run_id,
           "--data-dir", str(data_dir), "--results-dir", str(results_dir)]
if DOWNLOAD:
    command.append("--download")
if REMOVE_SOURCE:
    command.append("--remove-source-after-prep")
subprocess.run(command, check=True)
result_dir = results_dir / PROFILE / DATASET / run_id
print((result_dir / "summary.md").read_text())
print("Saved result files:", result_dir)
```

The single file is generated from the modular source. After editing the source, run `python scripts/build_colab_file.py` and commit the updated file. A prepared dataset must contain at least the requested profile count. If a later profile requires more vectors, prepare a larger subset; the runner does not silently reuse an undersized one. The Colab cell has not yet been tested on a live Colab runtime.

Once measured per-query rows exist, create portable summaries with:

```bash
python scripts/summarize.py --input results/small/sift_128/run_001/raw.csv --output-dir results/small/sift_128/run_001
```

This command recreates `summary.csv` and `summary.md` from existing raw measurements. The CSV schema is specified in the experiment protocol. The same command works on a local machine or in Colab, and the resulting small files can be copied back without transferring the dataset or index.

## Naming conventions

Use `snake_case` for Python modules, functions, configuration keys, and generated files. Name source modules by responsibility, such as `datasets.py`, `metadata.py`, `ivf.py`, `pabp.py`, and `evaluation.py`; add each only when implemented. Use stable dataset identifiers (`sift_128`, `gist_960`, `deep_96`, `glove_100`, `cohere_wikipedia`) and method identifiers (`exact_prefilter`, `ivf_postfilter`, `faiss_bitmap`, `pabp`) in configurations and result records. Include dataset, metadata distribution, selectivity, `nlist`, `nprobe`, block size, seed, and run ID in each result record rather than encoding the entire configuration in a filename.
