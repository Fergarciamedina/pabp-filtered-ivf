# PABP block-skipping ablation and stage profile

This follow-up uses the retained SIFT-128 source at 250,000 rows, the first 100 held-out queries, and the random and projection-correlated 1% masks from the main five-size campaign. The script checks base, query and mask hashes against the corresponding run manifests. It rebuilds the same 128-list IVF index at seed 42 and uses eight probes, 64-row blocks and `k=10`. [Main campaign](../scalability_5sizes/CAMPAIGN_MAP.md)

Both variants call the production `search_categorical` implementation. The control fills every presence word with the nonempty allowed mask, so the existing summary test visits every block. Both variants use the same category check, eligible-vector scoring and ranking. The control applies the category check to more rows. Each variant gets five warm-up queries and three timed repetitions. The two calls for a query are adjacent, and their order alternates across queries and repetitions. The script checks that every pair returns identical ranked IDs.

A separate instrumented pass records four coarse stage times for the pruned route and checks it against the production function's returned IDs and work counters. Block tests, block traversal and row-category gathers are grouped under `block_tests_and_filter`. The profile adds timing boundaries and has one sample per query. Use the paired, uninstrumented measurements for the end-to-end comparison.

| Layout | PABP p50 (ms) | All blocks p50 (ms) | Matched ranked-ID pairs |
| --- | ---: | ---: | ---: |
| Random | 0.162 | 0.268 | 300/300 |
| Correlated | 0.061 | 0.264 | 300/300 |

[Settings and aggregation](summary.json) · [Paired query timings and ID-check counts](paired_queries.csv) · [Random profile](profile_random.csv) · [Correlated profile](profile_correlated.csv)

## Repeat runs

Three fresh sequential processes ran the same paired protocol on the Apple M4 MacBook Air with the same software versions and one FAISS thread. The runner matched the base, query and eligibility-mask hashes. Both variants returned the same ranked IDs in all 1,800 new pairs, with the same row-check counts as the first run.

| Metadata | Pruning enabled p50 (ms) | Forced scan p50 (ms) | Forced scan / pruned p50 |
| --- | ---: | ---: | ---: |
| Random | 0.1630–0.1663 | 0.2692–0.2752 | 1.65–1.66× |
| Correlated | 0.0591–0.0602 | 0.2684–0.2704 | 4.48–4.57× |

The ranges are the minimum and maximum across three process runs. All three used the same 100 held-out queries. The p50 ratio divides the two medians within each process. The per-query median of paired speedups is reported separately in each summary. These measurements describe repeatability for this SIFT workload under the ablation protocol.

[Run 1](repeatability/run-1/) · [Run 2](repeatability/run-2/) · [Run 3](repeatability/run-3/)

## Reproduce the experiment

Run from the repository root with the research dependencies installed and a complete local copy of the main campaign:

```bash
python research/05_comparison/profile_pabp_ablation.py \
  --sift /path/to/sift-128-euclidean.hdf5 \
  --suite research/05_comparison/results/local_archive/suites/knn_scalability_5sizes_v2 \
  --output /path/to/new-ablation-results
```

The suite must contain the run manifests and retained predicate masks. [Source acquisition and reproduction](../../REPRODUCTION_GUIDE.md)
