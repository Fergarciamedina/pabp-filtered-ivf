# Reproducing the evaluation

```mermaid
flowchart LR
    SOURCE["Retained dataset sources"] --> STAGE["Temporary arrays for one family"]
    STAGE --> PREFIX["Memory-mapped prefixes by N"]
    PREFIX --> RUN["B1–B4 on CPU"]
    RUN --> OUTPUT["Scenario CSVs, manifests and checkpoints"]
    OUTPUT --> AUDIT["Audit and SVG comparisons"]
```

## Local execution

Follow the [repository quick start](../../README.md#reproduce-the-research) to install dependencies and run the SIFT validation. Omit `--dataset` to select all five families. Change indexed counts with `--sizes` or pass a JSON configuration with `--config`. A configuration may override any field in the [full protocol](../configs/scalability.json). Use a fresh `--run-id` for changed inputs or settings.

The benchmark checks available RAM and temporary disk space before staging each family. `--min-local-free-gb` sets the disk reserve for staging. `--min-source-free-gb` sets the reserve when downloading a missing source. Both default to 25 decimal GB. Use `--fit-resources` to record workloads that do not fit the available capacity and proceed with the rest. [Source locations](DATA_STATUS.md#source-layout)

## Google Colab CPU

Open the [Colab notebook](../notebooks/filtered_search_colab.ipynb), select a CPU runtime, choose **Run all** and authorize Drive. For a repository that requires authentication, grant the notebook access to a Colab secret named `PABP_GITHUB_TOKEN` with repository read access.

Drive stores sources under `MyDrive/pabp-evaluation/sources/` and outputs under `MyDrive/pabp-evaluation/results/suites/scalability/`. The runtime stages temporary arrays on its own disk. The notebook pins the selected Git revision for a campaign and records the available RAM, disk, selected counts and any resource exclusions. Resume with **Run all** on the same campaign. Use a new campaign ID to schedule additional sizes after exclusions. [Colab runtime limits](https://research.google.com/colaboratory/faq.html#resource-limits)

## Outputs and recovery

| Output | Contents |
| --- | --- |
| `plan.json` | Resolved indexed counts, parameter sweep, random seed, resource exclusions and source-code fingerprint |
| `progress.json` | Completed dataset and count pairs |
| `cases/n<N>/<dataset_id>/` | Atomic scenario outputs with per-query measurements, summaries and run manifests |
| `predicates/<dataset_id>/n<N>/` | Seeded eligibility masks used to validate resumed scenarios |
| `suite_summary.csv` and `b3_b4_comparison.csv` | Method-level summaries and paired bitmap/PABP measurements |
| `correctness_audit.json` and `comparison/` | Recomputed quality metrics, reference table and SVG figures |

Resume with the same run ID, configuration and code. The runner verifies input and predicate checksums for completed scenarios within a partially completed dataset and count. Use the same machine for timing comparisons. The scaling figures connect latency measurements only within the same CPU and platform group. For a partial campaign, `--stage export` regenerates summary tables and records the completion count.

## Compare methods with your own metadata

Supply separate base and query matrices with dtype `float32` and matching dimensions. Each base row is its vector ID. Use `l2` for squared Euclidean distance or `ip` for inner product. Normalize both matrices before using inner product for cosine.

```bash
python research/search_custom_data.py --base /path/to/base.npy --queries /path/to/queries.npy \
  --vectors 100000 --query-count 20 --metric l2 \
  --methods exact_prefilter ivf_postfilter faiss_bitmap pabp --output results/custom
```

Use `--categories` for an integer NumPy array with one category ID in `[0, 63]` per base row and `--allowed-categories` for the matching IDs. Alternatively, pass `--mask` with one Boolean per indexed row. The default predicate uses a ranked synthetic selection. The command saves per-query measurements and input checksums.

## Evaluate local vectors

Use the same base and queries to run B1–B4 over a list of indexed counts. Supply local, two-dimensional float32 NumPy matrices. This mode memory-maps local inputs, uses the project's seeded predicate generation to control selectivity, and reuses the same query prefix at each size. Choose counts available in the base and a configuration whose query count fits your query matrix.

```bash
python research/run_scalability.py --stage run --run-id local_validation \
  --base base.npy --queries queries.npy --metric l2 --sizes 100000 250000 \
  --config research/configs/scalability_validation.json
python research/audit_results.py --suite results/suites/local_validation
python research/visualize_results.py --suite results/suites/local_validation
```

For cosine similarity, normalize the base and queries to unit norm before using `ip`. Use [search_custom_data.py](../search_custom_data.py) for a one-size comparison with actual category labels or a supplied eligibility mask. [Measurement formulas](FORMULAS.md)
