# Five-size scalability campaign

## Scope

This campaign ran the four evaluated methods (B1 exact pre-filter, B2 IVF post-filter, B3 FAISS bitmap and B4 PABP) on SIFT, GIST, Deep, GloVe and Cohere Wikipedia. Each dataset used nested prefixes of 50,000, 100,000, 150,000, 200,000 and 250,000 vectors. The same 100 held-out queries were used at every size, with three timed repetitions per method. The predicate grid used 50%, 10%, 1% and 0.1% selectivity and both random and vector-correlated metadata.

The run contains 200 scenarios, 800 method-level summaries, 240,000 timed method-query records and 20,000 exact KNN reference-query records. KNN scores every row in the base and then applies the scenario predicate to form exact filtered top-10 ground truth. It validates B1 and supplies the truth for Recall@10; it is not a fifth competing method. Full-base scores are reused across selectivity masks for a given query, dataset size and metadata distribution. KNN cost is reported separately in [`knn_reference_summary.csv`](knn_reference_summary.csv).

## Audit

The independent audit recalculated recall and completeness for all 240,000 method-query records. B1 matched the exact filtered KNN IDs in every query and scenario. All 60,000 B3/B4 pairs returned equivalent scores within the configured tolerance; 59,997 returned identical ID sets. The other three pairs differed only in tied-score IDs. The benchmark's independent float64 check passed for the first query in each of the 200 scenarios.

## Reading the outputs

- [`RUNTIME_AND_HARDWARE.md`](RUNTIME_AND_HARDWARE.md) records machine specs and measured search/build costs.
- [`runtime_summary.json`](runtime_summary.json) contains the recovered wall-time span and deduplicated timers.
- [`machine.json`](machine.json) records the computer and software environment.
- [`suite_summary.csv`](suite_summary.csv) contains per-method recall, completeness, p50/p95 latency, sequential QPS, work counters, build costs and structure sizes.
- [`b3_b4_comparison.csv`](b3_b4_comparison.csv) contains paired PABP and bitmap results.
- [`reference_comparison.csv`](reference_comparison.csv) contains the four methods at the fixed anchor settings used in the figures.
- [`correctness_audit.json`](correctness_audit.json) contains the independent audit counts.
- [`plan.json`](plan.json) records the datasets, settings, code fingerprint and requested workload sizes.
- [Campaign map](../CAMPAIGN_MAP.md) explains the evaluation hierarchy and scenario counts.
- [Per-dataset method results](../CAMPAIGN_MAP.md) link to separate random and correlated folders for each family.
- [Across-dataset comparison](../across_datasets/FIVE_DATASET_COMPARISON.md) contains the multi-family summary and [figures grouped by distribution](../across_datasets/figures/FIGURE_INDEX.md).

Query-level CSVs, exact result IDs and per-scenario manifests remain in the ignored local suite at `research/05_comparison/results/local_archive/suites/knn_scalability_5sizes_v2/`. The raw datasets and generated masks also remain outside Git.

## Reproduce

From the repository root, with the five retained datasets in the documented `data/input/raw_dataset/<dataset>/source/` layout:

```bash
python research/05_comparison/run_scalability.py --stage run \
  --data-dir /path/to/data/input/raw_dataset \
  --config research/05_comparison/configs/scalability_5sizes_100q.json \
  --run-id knn_scalability_5sizes
python research/05_comparison/audit_results.py \
  --suite research/05_comparison/results/local_archive/suites/knn_scalability_5sizes_v2
python research/05_comparison/visualize_results.py \
  --suite research/05_comparison/results/local_archive/suites/knn_scalability_5sizes_v2
```

Use another run ID for a new run. Runtime depends on the CPU, available RAM, storage and source preparation.
