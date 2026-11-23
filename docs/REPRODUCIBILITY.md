# Reproducing the evaluation

| Record | Contents |
| --- | --- |
| Published measurements | Historical small and medium runs with predicate-specific Boolean summaries |
| Categorical measurements | Separate runs with reusable categorical bitsets |
| Suite plan | Resolved vector counts, grid, seed, methods, and source fingerprint |
| Scenario directory | Raw per-query IDs and timings, summaries, input hashes, build measurements, and runtime details |
| Colab campaign | Pinned Git revision, persistent dataset cache, saved workloads, and scenario checkpoints |

## Colab CPU workflow

Open the portable notebook provided with the project and select **Run all** on a CPU runtime. The portable copy includes the revision it runs. The [repository notebook](../notebooks/filtered_search_colab.ipynb) can also clone the repository. For authenticated clone access, configure the Colab secret `PABP_GITHUB_TOKEN` with read access. Authorize Drive when Colab prompts. Leave the campaign ID unchanged on resume. Colab resource limits vary by runtime. [Colab FAQ](https://research.google.com/colaboratory/faq.html#resource-limits)

```mermaid
flowchart LR
    A["Check current RAM and disk"] --> B["Pin workload size in Drive"]
    B --> C["Stage one dataset on local disk"]
    C --> D["Run shared B1–B4 scenarios"]
    D --> E["Checkpoint each scenario to Drive"]
    E --> F["Consolidate CSVs and SVGs"]
```

Drive stores the inputs and outputs in `MyDrive/pabp-evaluation/`. The `datasets/` directory holds prepared arrays. The campaign retains the exact eligibility masks under `predicates/`. Each `campaigns/<run_id>/` directory holds the resolved settings, run state, scenario results, and exported comparisons. Use one running notebook per campaign. A runtime restart can change the CPU, so every case records its runtime session and CPU. Compare methods within a scenario and identify the host when comparing latency across runs.

The `scale` profile targets one million vectors each for SIFT, GIST, Deep, and GloVe, and 600,000 for Cohere. The workflow selects the largest supported tier that fits its RAM and local disk estimates. It holds the selected count fixed after writing the campaign state. If that count cannot fit after a restart, the campaign stops safely. A different workload size uses a new campaign ID. The disk check covers local staging and a bounded full-source fallback, plus a local free-space reserve. Drive quota errors can still come from the service.

The HDF5 reader prefers existing sources and tries bounded range reads before a temporary whole-file download. Cohere uses the pinned Simple English Parquet shards and reads only one raw shard at a time. Search and timing use local prepared arrays. Checkpoint writes happen after timing and use a temporary directory on the destination filesystem. Only a completed scenario directory is eligible for resume.

## Local commands

From the repository root with Python 3.11 and `requirements-analysis.txt` installed:

```bash
PYTHONPATH=src python -m unittest discover -s tests
python scripts/run_benchmark.py --suite --stage plan --profile scale --pabp-variant categorical --config configs/scale_evaluation.json
python scripts/run_benchmark.py --suite --stage all --profile scale --dataset sift_128 \
  --config configs/scale_evaluation.json --pabp-variant categorical --run-id sift_categorical
```

Use `--data-dir` and `--results-dir` for custom locations. Resume with the same options and add `--resume`. Keep the dataset fixed within each scenario. The benchmark validates input hashes, checks returned IDs for eligibility, independently scores the first exact query for each predicate in float64, and requires B3/B4 score equivalence when their returned ID sets differ.

To reproduce the historical runs with their original implementation, check out commit `cff7474` and use the published small and medium settings. The current `--pabp-variant mask` code path retains the older algorithm for new side-by-side measurements. Its measurements use the current runner and receive a new run ID.

The workflow was exercised locally on real SIFT data with an intentionally missing scenario. The second invocation wrote only that scenario, retained the other three, and completed the raw metrics audit. A clean local dependency installation also reproduced the four-method SIFT check and its audit. The authenticated Colab runtime and Drive mount remain to be tested.
