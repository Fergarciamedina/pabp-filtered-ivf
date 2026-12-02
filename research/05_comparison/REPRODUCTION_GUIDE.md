# Reproducing the evaluation

For the full code path, dataset formats, required fields, memory behavior and per-stage outputs, see the [code and data execution flow](architecture/EXECUTION_FLOW.md).

```mermaid
flowchart LR
    SOURCE["Retained dataset sources"] --> STAGE["Temporary arrays for one family"]
    STAGE --> PREFIX["Memory-mapped prefixes by N"]
    PREFIX --> RUN["B1–B4 on CPU"]
    RUN --> OUTPUT["Scenario CSVs, manifests and checkpoints"]
    OUTPUT --> AUDIT["Audit and SVG comparisons"]
```

## Local execution

The default paths are `research/data/sources/` for retained source datasets, `research/05_comparison/results/local_archive/suites/<run-id>/` for detailed generated runs, and the operating system temporary directory for staging. Git ignores `results/local_archive/` as a whole. Set `--results-dir` or `PABP_RESULTS_DIR` to store run details elsewhere. The tracked result folders and historical archive policy are described in the [results guide](results/RECORDED_EXPERIMENTS.md).

Paths are runtime options, separate from experimental settings. Set `--data-dir`, `--results-dir` and `--work-dir` on `run_scalability.py`, or use `PABP_DATA_DIR` and `PABP_RESULTS_DIR` for the first two defaults. `--config` selects a JSON experiment configuration; it controls sizes, query count, warm-up, repetitions, seed and parameter sweeps, not filesystem locations. By default, the runner writes each campaign to `results/local_archive/suites/<run-id>/`. Pass that folder to `audit_results.py --suite`; the visualizer writes figures to `<suite>/comparison/` unless `--output` is supplied. `search_custom_data.py` requires an explicit `--output` directory. These options let the same code read local/Drive sources and write results to another disk without editing source files.

Follow the [repository quick start](../../README.md#reproduce-and-inspect-results) to install dependencies and run the SIFT validation. Omit `--dataset` to select all five families. Replace `--download` with `--data-dir /path/to/sources` if the source files are already retained in the [documented layout](DATASETS.md#source-layout).

To rerun both experiment designs with the current implementation:

```bash
python research/05_comparison/run_scalability.py --stage run --download --resume \
  --config research/05_comparison/configs/scalability_100q.json --run-id reference_rerun
python research/05_comparison/run_scalability.py --stage run --download --resume \
  --config research/05_comparison/configs/scalability_validation.json --run-id sweep_rerun
```

The JSON file `configs/scalability.json` defines the shared campaign settings and default parameter grid. `configs/scalability_100q.json` and `configs/scalability_validation.json` override it for the reference and sensitivity campaigns. Change indexed counts in JSON or with `--sizes`; select a different JSON with `--config`. Use a fresh `--run-id` for changed inputs or settings. To reproduce the audit and plots from saved measurements, use the [recorded experiment archives](results/RECORDED_EXPERIMENTS.md).

For a denser scalability curve over the available 250k prefixes, use [`configs/scalability_5sizes_100q.json`](configs/scalability_5sizes_100q.json). It evaluates 50k, 100k, 150k, 200k and 250k with the reference query count and fixed anchor parameters. The independent KNN reference scores every row in the base, reuses each query's score vector across selectivity masks, records exact filtered IDs and reference cost in `knn_reference.csv`, and checks B1's exact filtered results. It is excluded from the B1–B4 competition plots. Use `summarize_knn_reference.py` to aggregate its scan cost separately.

The completed five-size campaign is summarized in [`results/scalability_5sizes/`](results/RECORDED_EXPERIMENTS.md#five-size-scalability-campaign). Detailed per-query outputs remain in the ignored `results/local_archive/suites/<run-id>/` folder.

The separate five-size `nprobe` sweep uses [`configs/nprobe_5sizes_4_16.json`](configs/nprobe_5sizes_4_16.json) to evaluate `nprobe=4` and `16` at the same five counts. It keeps `nlist=128`, block size 64 and candidate budget 100 fixed. It does not rerun `nprobe=8`; comparison figures reuse the `nprobe=8` summaries from `scalability_5sizes`. The runner shares B1 reference timings within each filter condition and reuses full-base KNN score scans across selectivities and probe settings. Curated outputs belong under [`results/sweep/nprobe_5sizes_4_16/`](results/sweep/nprobe_5sizes_4_16/campaign_summary/ANALYSIS.md); detailed records remain under `results/local_archive/suites/nprobe_5sizes_4_16/`.

To regenerate the method/dataset result pages, side-by-side tables and separate random/correlated result folders from a completed suite, use the matching campaign summary:

```bash
python research/05_comparison/organize_dataset_results.py \
  --campaign-summary research/05_comparison/results/scalability_5sizes/campaign_summary
```

The dataset comparison index links to `by_dataset/<dataset>/random/` and `by_dataset/<dataset>/correlated/`. Each contains B1–B4 measurements and the corresponding KNN reference costs. `visualize_results.py` writes figures into separate distribution folders by default; pass `--distribution random` or `--distribution correlated` to regenerate only one group. See the [campaign map](results/scalability_5sizes/CAMPAIGN_MAP.md) for the result hierarchy.

The benchmark checks available RAM and temporary disk space before staging each family. `--min-local-free-gb` sets the disk reserve for staging. `--min-source-free-gb` sets the reserve when downloading a missing source. Both default to 25 decimal GB. Use `--fit-resources` to record workloads that do not fit the available capacity and proceed with the rest. [Source locations](DATASETS.md#source-layout)

## Match the recorded source revisions

The 100-query reference used `2e10502`. The 560-case sweep used `a537a5d`, when the runner lived under `scripts/`. Organizing the method packages and changing the default output path changes the source fingerprint. Use a new run ID to rerun on the current revision. The audit and plot readers can open the recorded archives or completed historical runs regardless of their location.

For the reference run with the original source revision, use the reference configuration in the current checkout with the runner in the historical checkout. The explicit result path keeps outputs together.

```bash
reference_config="$PWD/research/05_comparison/configs/scalability_100q.json"
shared_results="$PWD/research/05_comparison/results"
git worktree add --detach ../pabp-reference-2e10502 2e10502
cd ../pabp-reference-2e10502
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/requirements.txt
python research/run_scalability.py --stage run --download --resume \
  --config "$reference_config" --results-dir "$shared_results" --run-id reference_original
```

For the sweep, start again at the root of the current checkout and use its historical layout:

```bash
shared_results="$PWD/research/05_comparison/results"
git worktree add --detach ../pabp-sweep-a537a5d a537a5d
cd ../pabp-sweep-a537a5d
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/run_scalability.py --stage run --download --resume \
  --config configs/scalability_validation.json --results-dir "$shared_results" --run-id sweep_original
```

The current scripts audit and plot either archived run. Repeating the experiment may produce different timings on a different machine.

## Google Colab CPU

Open the [Colab notebook](notebooks/filtered_search_colab.ipynb), select a CPU runtime, choose **Run all** and authorize Drive. For a repository that requires authentication, grant the notebook access to a Colab secret named `PABP_GITHUB_TOKEN` with repository read access.

Drive stores sources under `MyDrive/pabp-evaluation/sources/` and outputs under `MyDrive/pabp-evaluation/results/suites/scalability/`. The runtime stages temporary arrays on its own disk. The notebook pins the selected Git revision for a campaign and records the available RAM, disk, selected counts and any resource exclusions. Resume with **Run all** on the same campaign. Use a new campaign ID to schedule additional sizes after exclusions. [Colab runtime limits](https://research.google.com/colaboratory/faq.html#resource-limits)

## Outputs and recovery

| Output | Contents |
| --- | --- |
| `plan.json` | Resolved indexed counts, parameter sweep, random seed, resource exclusions and source-code fingerprint |
| `progress.json` | Completed dataset/count pairs, run start/completion timestamps, wall duration, and per-stage elapsed times |
| `cases/n<N>/<dataset_id>/` | Atomic scenario outputs with per-query measurements, summaries and run manifests |
| `predicates/<dataset_id>/n<N>/` | Seeded eligibility masks used to validate resumed scenarios |
| `suite_summary.csv` and `b3_b4_comparison.csv` | Method-level summaries and paired bitmap/PABP measurements |
| `cases/.../knn_reference.csv` | Exact filtered KNN result IDs and full-base scan cost for each query and scenario |
| `cases/.../timing.json` | Per-case elapsed time for full-base score generation, B1 sampling/warm-up, float64 validation, method search/validation and output writing |
| `correctness_audit.json` and `comparison/` | Recomputed quality metrics, reference table and SVG figures |

Resume with the same run ID, configuration and code. The runner verifies input and predicate checksums for completed scenarios within a partially completed dataset and count. Use the same machine for timing comparisons. The scaling figures connect latency measurements only within the same CPU and platform group. For a partial campaign, `--stage export` regenerates summary tables and records the completion count.

## Compare methods with your own metadata

Supply separate base and query matrices with dtype `float32` and matching dimensions. Each base row is its vector ID. Use `l2` for squared Euclidean distance or `ip` for inner product. Normalize both matrices before using inner product for cosine.

```bash
python research/05_comparison/search_custom_data.py --base /path/to/base.npy --queries /path/to/queries.npy \
  --vectors 100000 --query-count 20 --metric l2 \
  --methods exact_prefilter ivf_postfilter faiss_bitmap pabp --output research/05_comparison/results/custom/example
```

Use `--categories` for an integer NumPy array with one category ID in `[0, 63]` per base row and `--allowed-categories` for the matching IDs. Alternatively, pass `--mask` with one Boolean per indexed row. The default predicate uses a ranked synthetic selection. The command saves per-query measurements and input checksums.

## Evaluate local vectors

Use the same base and queries to run B1–B4 over a list of indexed counts. Supply local, two-dimensional float32 NumPy matrices. This mode memory-maps local inputs, uses the project's seeded predicate generation to control selectivity, and reuses the same query prefix at each size. Choose counts available in the base and a configuration whose query count fits your query matrix.

```bash
python research/05_comparison/run_scalability.py --stage run --run-id local_validation \
  --base base.npy --queries queries.npy --metric l2 --sizes 100000 250000 \
  --config research/05_comparison/configs/scalability_validation.json
python research/05_comparison/audit_results.py --suite research/05_comparison/results/local_archive/suites/local_validation
python research/05_comparison/visualize_results.py --suite research/05_comparison/results/local_archive/suites/local_validation
```

For cosine similarity, normalize the base and queries to unit norm before using `ip`. Use [search_custom_data.py](search_custom_data.py) for a one-size comparison with actual category labels or a supplied eligibility mask. [Measurement formulas](METRICS_AND_FORMULAS.md)
