# Reproducing the evaluation

| Location | Purpose |
| --- | --- |
| GitHub | Code, dependency pins, experiment configurations, documentation, and measured summaries |
| Drive source store | One official HDF5 file per ANN-Benchmarks family or the required pinned Cohere shards |
| Colab runtime disk | One temporary float32 base and query pair for the active family |
| Drive result store | Plans, resolved sizes, predicate masks, per-scenario outputs, and figures |

## Colab CPU workflow

Open the portable notebook and select **Run all** on a CPU runtime. Authorize Drive. The portable notebook contains the exact code revision. The [repository notebook](../notebooks/filtered_search_colab.ipynb) also supports authenticated cloning with the Colab secret `PABP_GITHUB_TOKEN`. [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)

```mermaid
flowchart LR
    SOURCE["Persistent source on Drive"] --> STAGE["One temporary array per family"]
    STAGE --> PREFIX["Views of the first N rows"]
    PREFIX --> RUN["B1–B4 with fixed queries"]
    RUN --> DRIVE["Scenario checkpoints on Drive"]
```

The notebook uses `MyDrive/pabp-evaluation/sources/` for one retained source per family. It checks for existing files before downloading, including the original flat Drive layout. Results appear in `MyDrive/pabp-evaluation/results/suites/categorical_by_n/`. Preparation and timed search use local runtime arrays. Drive I/O is outside the timed queries.

The notebook checks current RAM and disk at planning time. It records unavailable sizes under `skipped_resources` rather than silently substituting a different count. A campaign keeps its selected workloads on resume. If a later runtime cannot accommodate a saved size, it stops before staging that family. Use a new campaign ID to add sizes under a different resource budget. Keep one runtime active per campaign.

## Local commands

Install Python 3.11 with `requirements-analysis.txt` and place the originals under your data directory.

```bash
PYTHONPATH=src python -m unittest discover -s tests
python scripts/run_scalability.py --stage plan
python scripts/run_scalability.py --stage run --data-dir /path/to/data \
  --dataset sift_128 --sizes 100000 250000 --run-id sift_by_n
python scripts/analyze_results.py --suite results/suites/sift_by_n --check-only
python scripts/plot_scalability.py --input results/suites/sift_by_n/suite_summary.csv \
  --output results/suites/sift_by_n/comparison
```

Use `--resume` with the same options to continue. Completed size groups are recorded in `progress.json`. Within an incomplete size group, existing scenarios are checked against the configuration, prefix, query, and predicate hashes and then skipped. The staging maximum can change after interruption without changing the identity of a smaller prefix. Each scenario stores the environment and runtime session. Latency plots distinguish CPU and platform groups.

The default campaign uses [scalability.json](../configs/scalability.json). The local verification used [scalability_validation.json](../configs/scalability_validation.json) to keep its duration low. The local resume test restaged smaller SIFT and Cohere prefixes and reran only the two missing scenarios. The previous workflow was also tested with an isolated local dependency installation. Authenticated execution of the full size grid on Colab remains pending.

## Historical reproduction

The published active-mask results were measured at `cff7474`. The earlier categorical small and scale results were measured with the runner published at `c00f650`. Each version and config is documented in [results](RESULTS.md). The historical CLI remains available when prepared profile arrays are needed. The current prefix protocol uses a different predicate-ranking scheme and should be analyzed as its own campaign.
