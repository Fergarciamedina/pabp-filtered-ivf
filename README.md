# Predicate-Aware Block Pruning for Filtered IVF Search

This repository compares four filtered vector search methods on FAISS IVF indexes. The reusable categorical summaries are implemented in `src/pabp/categorical_blocks.py`. FAISS supplies IVF construction and the bitmap-filtered baseline.

| Method | Description |
| --- | --- |
| `exact_prefilter` | B1. Score every eligible vector and compute exact filtered ground truth. |
| `ivf_postfilter` | B2. Retrieve IVF candidates and apply the predicate afterward. |
| `faiss_bitmap` | B3. Apply FAISS `IDSelectorBitmap` during IVF search. |
| `pabp` | B4. Intersect reusable categorical bitsets with the predicate and skip non-matching blocks. |

The study covers five dataset families. The current protocol uses **N**, the indexed vector count, as the main scaling variable. [Four-method results](docs/RESULTS.md) compare recall and latency across the baselines and PABP. [System diagrams](docs/SYSTEM_DESIGN.md) show the algorithm and software components. [Data](docs/DATA_STATUS.md), [experimental protocol](docs/EXPERIMENTS.md), [requirements](docs/REQUIREMENTS.md), and [attribution](docs/ATTRIBUTION.md) describe provenance and limitations.

## Install

Use Python 3.11 from the repository root.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

For Colab, open the portable evaluation notebook and select **Run all**. The [repository notebook](notebooks/filtered_search_colab.ipynb) also supports authenticated cloning. The notebook stages one dataset at a time on local disk and saves completed scenarios to Drive. [Reproducibility and resume](docs/REPRODUCIBILITY.md)

To inspect existing measurements without rerunning searches, open [compare_measured_results.ipynb](notebooks/compare_measured_results.ipynb). It filters the published table by dataset, profile, distribution, and selectivity.

## Evaluate scalability by indexed vector count

Place the originals under `data/<dataset>/source/`, or point `--data-dir` to an existing source store. Use `--download` to fetch missing originals once. The [dataset guide](docs/DATA_STATUS.md) lists source counts and download locations.

```bash
python scripts/run_scalability.py --stage plan
python scripts/run_scalability.py --stage run --dataset sift_128 --sizes 100000 250000 500000 1000000
```

Omitting `--dataset` selects all five families. The default plan uses 100k, 250k, 500k and 1M base rows, capped at 600k for Cohere Wikipedia. Each family stages one temporary matrix at its largest scheduled size, shares its first `N` rows across methods, and holds queries and repetitions constant. Switch storage with `--data-dir`, `--work-dir`, and `--results-dir`. The Mac default reserves 25 GB of free disk. Resume with the same run ID and settings using `--resume`. [Reproducibility and Colab](docs/REPRODUCIBILITY.md)

The older `scripts/run_benchmark.py` and `configs/profiles.json` retain profile-based experiments for historical reproduction.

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
| `scripts/run_scalability.py` | Size-based campaigns, resource checks, and checkpoints |
| `scripts/scalability_inputs.py` | Source reuse, prefix staging, and stable predicate rankings |
| `scripts/run_benchmark.py` | Shared experiment runner and historical profile CLI |
| `scripts/run_suite.py` | Parameter sweeps and consolidated results |
| `scripts/prepare_datasets.py` | Select and prepare dataset profiles |
| `scripts/prepare_hdf5.py` | Read HDF5 vectors and write memory-mapped arrays |
| `scripts/search_custom_data.py` | Compare chosen methods on user-provided `.npy` arrays |
| `scripts/analyze_results.py`, `scripts/compare_scales.py`, and `scripts/visualize_results.py` | Audit measurements and create comparison tables and figures |
| `configs/` | Dataset sizes, sweep settings, and measured-run configurations |
| `notebooks/filtered_search_colab.ipynb` | Hosted CPU evaluation and resume |
| `scripts/plot_scalability.py` | Compare recall and latency against measured values of N |
| `results_published/` | Measured summary table, brief, and figures |

Dataset files and newly generated results are excluded from Git. The published tables contain per-method summaries. Original per-query records and full run manifests stay with the experiment artifacts. [Results inventory](docs/RESULTS.md)
