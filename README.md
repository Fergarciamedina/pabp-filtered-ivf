# Predicate-Aware Block Pruning for Filtered IVF Search

This repository compares four filtered vector search methods on FAISS IVF indexes. The reusable categorical summaries are implemented in `src/pabp/categorical_blocks.py`. FAISS supplies IVF construction and the bitmap-filtered baseline.

| Method | Description |
| --- | --- |
| `exact_prefilter` | B1. Score every eligible vector and compute exact filtered ground truth. |
| `ivf_postfilter` | B2. Retrieve IVF candidates and apply the predicate afterward. |
| `faiss_bitmap` | B3. Apply FAISS `IDSelectorBitmap` during IVF search. |
| `pabp` | B4. Skip blocks whose predicate-specific Boolean summaries cannot match. |

Small and medium experiments cover five dataset families. [Four-method results](docs/RESULTS.md) compare recall and latency across the baselines and PABP. [System diagrams](docs/SYSTEM_DESIGN.md) show the algorithm and software components. [Published results](results_published/RESULTS.md) include scenario-level measurements and figures. [Data](docs/DATA_STATUS.md), [experimental protocol](docs/EXPERIMENTS.md), [requirements](docs/REQUIREMENTS.md), and [attribution](docs/ATTRIBUTION.md) describe provenance and limitations.

## Install

Use Python 3.11 from the repository root.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

For Colab, open the portable evaluation notebook and select **Run all**. The [repository notebook](notebooks/filtered_search_colab.ipynb) also supports authenticated cloning. The notebook stages one dataset at a time on local disk and saves completed scenarios to Drive. [Reproducibility and resume](docs/REPRODUCIBILITY.md).

To inspect existing measurements without rerunning searches, open [compare_measured_results.ipynb](notebooks/compare_measured_results.ipynb). It filters the published table by dataset, profile, distribution, and selectivity.

## Run an approved dataset

Download an ANN-Benchmarks HDF5 file from the source table in [data documentation](docs/DATA_STATUS.md). Place it at `data/<dataset>/source/<filename>`. For Cohere, the preparation command can fetch the required official shards. Select `small`, `medium`, `large`, or `scale` with `--profile`. The categorical bitset implementation is the default. Use `--pabp-variant mask` to benchmark the historical implementation with the current runner.

```bash
python scripts/run_benchmark.py --suite --stage prepare --dataset sift_128 --profile small
python scripts/run_benchmark.py --dataset sift_128 --profile small \
  --methods exact_prefilter ivf_postfilter faiss_bitmap pabp \
  --selectivity 0.1 --distribution random --queries 20 --run-id sift_example
```

The first command prepares vectors, queries, and reproducible metadata. The second executes the selected methods. Exact filtered ground truth is computed for every query, even when `exact_prefilter` is not selected for the output. The result directory contains `raw.csv`, `summary.csv`, `summary.md`, and `run.json`. Use a new run ID for each execution.

To reproduce the full parameter sweep, use the same entry point. Run the plan first to inspect the selected scenarios.

```bash
python scripts/run_benchmark.py --suite --stage plan --profile small --dataset sift_128
python scripts/run_benchmark.py --suite --stage run --profile small --dataset sift_128 --run-id sift_sweep
```

Use `--data-dir` and `--results-dir` to choose storage paths. Preparation runs one dataset at a time and defaults to reserving 25 GB free space and limiting the data and results directory to 20 GB. These limits are configurable with `--min-free-gb` and `--max-project-gb`. When the HDF5 source is absent, bounded HTTP range access is attempted. Use `--download-hdf5 --max-transfer-gb 4` to permit a temporary complete source download. The Cohere loader uses pinned Parquet shards.

## Run your own vectors

Supply separate two-dimensional `.npy` arrays for base and query vectors, both `float32` with the same dimension. A row in the base array is its vector ID. `--vectors` selects the first N base rows. `--metric l2` uses squared Euclidean distance. `--metric ip` uses inner product. Normalize both arrays yourself before using inner product for cosine similarity.

```bash
python scripts/search_custom_data.py --base /path/base.npy --queries /path/queries.npy \
  --vectors 100000 --query-count 20 --metric l2 \
  --methods exact_prefilter faiss_bitmap pabp --selectivity 0.1 \
  --nlist 128 --nprobe 8 --block-size 64 --output results/my_run
```

The command generates a seeded synthetic eligibility mask by default. For categorical metadata, pass `--categories /path/categories.npy --allowed-categories 1 4` with category IDs from 0 to 63. To use your own predicate, pass `--mask /path/mask.npy`, a boolean array with one value per indexed vector. The output contains `queries.csv` with exact IDs, selected methods' IDs, recall, completeness, and timings, plus `run.json` with input checksums and parameters. The custom-data command runs one configuration. It accepts different vector dimensions and row counts through the specified input format.

## Code and outputs

| Path | Purpose |
| --- | --- |
| `src/pabp/search.py` | Shared IVF construction, baselines, eligibility masks, and historical PABP |
| `src/pabp/categorical_blocks.py` | Reusable categorical bitsets and query logic |
| `scripts/run_benchmark.py` | Run one approved-dataset scenario or call the suite |
| `scripts/run_suite.py` | Parameter sweeps and consolidated results |
| `scripts/prepare_datasets.py` | Select and prepare dataset profiles |
| `scripts/prepare_hdf5.py` | Read HDF5 vectors and write memory-mapped arrays |
| `scripts/search_custom_data.py` | Compare chosen methods on user-provided `.npy` arrays |
| `scripts/analyze_results.py`, `scripts/compare_scales.py`, and `scripts/visualize_results.py` | Audit measurements and create comparison tables and figures |
| `configs/` | Dataset sizes, sweep settings, and measured-run configurations |
| `notebooks/filtered_search_colab.ipynb` | Hosted CPU evaluation and resume |
| `scripts/run_colab_evaluation.py` | Dataset staging, resource checks, and campaign state |
| `results_published/` | Measured summary table, brief, and figures |

Dataset files and newly generated results are excluded from Git. The published table contains per-method summaries. Original per-query artifacts and full run manifests are not included in the repository. Published timing estimates use limited samples; see the [results brief](results_published/RESULTS.md).
