# Experimental results

The historical small and medium evaluation (PABP `mask` version) compares exact pre-filtering (B1), IVF post-filtering (B2), FAISS bitmap filtering (B3), and PABP (B4). The vectors and queries come from five real datasets. Synthetic Boolean eligibility masks control the filter selectivity and distribution. The published [measurements table](../results_published/measurements.csv) contains all 2,240 method summaries from 560 scenarios.

| Evaluation | Base vectors per family | Queries | Repetitions | Scenarios per family |
| --- | --- | ---: | ---: | ---: |
| Small | 50,000–100,000 | 20 | 2 | 56 |
| Medium | 200,000–1,000,000 | 10 | 1 | 56 |

The experiments ran on an Apple M4 MacBook Air with 16 GB unified memory. Both profiles use four selectivities, two metadata distributions, and an anchored sweep of `nprobe`, `block_size`, and the B2 candidate budget. The documented [protocol](EXPERIMENTS.md) defines the metrics and counting rules.

## Categorical bitset evaluation

| Run | Families | Base counts | Scenarios | Timed searches per method and scenario |
| --- | --- | --- | ---: | ---: |
| Local small | SIFT, GIST, Deep, GloVe, Cohere | 50,000–100,000 | 280 | 300 |
| Local scale | SIFT, Deep, GloVe | 1,000,000 each | 168 | 300 |

These earlier categorical runs use 100 queries, three repetitions, and five warm-up queries. PABP and FAISS bitmap returned identical ID sets in all 134,400 paired searches. Offline checks recalculated recall and completeness for all 537,600 measured searches. The runner independently checked the first B1 query in float64 for each workload and predicate. The [audit records](../results_published/categorical/correctness_audits.json) and [resolved plans](../results_published/categorical/run_plans.json) identify the evidence.

| Profile | Four methods (2×2) | Recall by family (2×3) | Latency by family (2×3) |
| --- | --- | --- | --- |
| Small | [Recall–latency panels](../results_published/categorical/figures/small_method_tradeoffs.svg) | [Recall](../results_published/categorical/figures/small_recall_all_methods.svg) | [Latency](../results_published/categorical/figures/small_latency_all_methods.svg) |
| Scale, local subset | [Recall–latency panels](../results_published/categorical/figures/scale_method_tradeoffs.svg) | [Recall](../results_published/categorical/figures/scale_recall_all_methods.svg) | [Latency](../results_published/categorical/figures/scale_latency_all_methods.svg) |

[Categorical measurements](../results_published/categorical/measurements.csv) include the full sweeps. [Reference subset](../results_published/categorical/reference_comparison.csv) includes both distributions and all selectivities. The images use the reference settings and random metadata. Construction time, serialized IVF bytes, bitmap size, category and summary array bytes, copied IDs, and process peak RSS appear separately in the measured CSV. Peak RSS covers the entire worker process and includes memory used during validation.

The historical results below use the original active-mask implementation and smaller query samples. Compare effect sizes within a run or use a matched rerun for latency differences between implementations.

## Scaling by indexed vector count

| Run | Status | Counts per family | Queries × repetitions | Scenarios |
| --- | --- | --- | ---: | ---: |
| Categorical prefix validation | Completed locally on Apple M4 | 100k and 250k, all five families | 4 × 2 | 560 |
| Categorical prefix campaign | Pending on Colab CPU | 100k, 250k, 500k, and 1M. Cohere caps at 600k. | 100 × 3 | 1,120 planned |

In the local validation, each family used the same query checksum at both sizes. All 4,480 B3–B4 paired searches returned identical ID sets. The offline auditor recalculated recall and completeness from 17,920 raw measurements. The runner independently checked the first B1 query in float64 for 80 distinct dataset, size, distribution, and selectivity combinations. In the resume test, both missing scenarios were recreated at the correct prefix and 558 completed scenario manifests remained byte-identical. [Validation record](../results_published/scalability_validation/audit.json)

Use the full prefix campaign to estimate scaling trends. The validation used eight measured calls per method and scenario, so it offers limited evidence about latency percentiles. Compare timing curves within a CPU and platform group. The historical measurements retain their original query sample, predicate assignment, and PABP implementation. [Reproduction workflow](REPRODUCIBILITY.md)

The validation comparison table covers all four methods, both metadata distributions, and all four selectivities at the reference settings. The 2×3 figures use random metadata and 1% selectivity. [Comparison CSV](../results_published/scalability_validation/reference_comparison.csv) · [Recall by N](../results_published/scalability_validation/recall_by_n.svg) · [Median latency by N](../results_published/scalability_validation/latency_by_n.svg)

## Historical four-method comparison

Each cell below shows **Recall@10 / median latency in milliseconds**. The table uses the reference parameters `nlist=128`, `nprobe=8`, `block_size=64`, B2 budget `100`, random metadata, and **1% selectivity**. These values show one controlled configuration. Use the figures and CSV for the other selectivities, distributions, and parameter settings.

| Profile | Dataset | B1 Exact | B2 Post-filter | B3 Bitmap | B4 PABP |
| --- | --- | ---: | ---: | ---: | ---: |
| Small | SIFT | 1.00 / 0.078 | 0.06 / 0.083 | 0.77 / 0.016 | 0.77 / 0.043 |
| Small | GIST | 1.00 / 0.360 | 0.07 / 0.558 | 0.70 / 0.042 | 0.70 / 0.106 |
| Small | Deep | 1.00 / 0.060 | 0.09 / 0.061 | 0.80 / 0.014 | 0.80 / 0.038 |
| Small | GloVe | 1.00 / 0.030 | 0.05 / 0.051 | 0.36 / 0.012 | 0.36 / 0.027 |
| Small | Cohere | 1.00 / 0.198 | 0.17 / 0.534 | 0.66 / 0.036 | 0.66 / 0.073 |
| Medium | SIFT | 1.00 / 0.490 | 0.12 / 0.321 | 0.90 / 0.064 | 0.90 / 0.190 |
| Medium | GIST | 1.00 / 3.016 | 0.07 / 2.613 | 0.78 / 0.177 | 0.78 / 0.438 |
| Medium | Deep | 1.00 / 0.831 | 0.08 / 0.455 | 0.95 / 0.120 | 0.95 / 0.349 |
| Medium | GloVe | 1.00 / 0.131 | 0.07 / 0.138 | 0.45 / 0.027 | 0.45 / 0.086 |
| Medium | Cohere | 1.00 / 2.146 | 0.12 / 2.201 | 0.85 / 0.136 | 0.85 / 0.325 |

[Historical active-mask results brief](../results_published/HISTORICAL_MASK_RESULTS.md)

At this reference setting, B3 and B4 have the same recall in each table row. B2 uses a fixed candidate budget of 100, so filtering can leave too few eligible candidates. This table alone does not establish results for other candidate budgets.

## Historical recall and latency by selectivity

The following figures show all four methods with random metadata and the reference parameters. The latency axis is logarithmic. Curves are measured separately for each dataset and profile.

| Profile | Filtered Recall@10 | Median latency |
| --- | --- | --- |
| Small | [Recall figure](../results_published/figures/small_recall_all_methods.svg) | [Latency figure](../results_published/figures/small_latency_all_methods.svg) · [2×2 methods](../results_published/figures/small_method_tradeoffs.svg) |
| Medium | [Recall figure](../results_published/figures/medium_recall_all_methods.svg) | [Latency figure](../results_published/figures/medium_latency_all_methods.svg) · [2×2 methods](../results_published/figures/medium_method_tradeoffs.svg) |

![Small profile recall for the four methods](../results_published/figures/small_recall_all_methods.svg)

![Small profile median latency for the four methods](../results_published/figures/small_latency_all_methods.svg)

The [reference comparison CSV](../results_published/reference_comparison.csv) includes all four methods, both metadata distributions, four selectivities, and both profiles. It also includes completeness, p95, sequential QPS, work counts, build time, and process peak RSS. The [full measurements CSV](../results_published/measurements.csv) includes the remaining parameter sweeps.

## Block pruning and work

![Small profile blocks skipped for both metadata distributions](../results_published/figures/small_block_skipping.svg)

At the small reference settings, PABP skipped 0–5.3% of visited blocks at 50% selectivity and 93.1–99.3% at 0.1% selectivity across dataset and distribution combinations. The difference reflects how eligibility is distributed across blocks. A skipped block avoids its individual eligibility checks, while each visited block still incurs a summary check.

For the same small reference settings, the observed B3/PABP median-latency ratio ranged from 0.12–0.32 at 50% selectivity and 0.76–1.89 at 0.1%. A ratio above 1 indicates lower PABP median latency. These observations are descriptive and do not isolate the cost of Python execution or individual operations.

## Correctness and interpretation

| Check or limitation | Evidence |
| --- | --- |
| Filtered ground truth | B1 computes the exact eligible top 10 for each query and predicate. |
| B3–B4 agreement | Recorded B3 and B4 ID sets matched across the small and medium scenarios. |
| Independent spot check | Float64 exhaustive scoring checked the first query in 80 reference predicate configurations. |
| Memory | Maximum recorded process peak RSS was 4.24 GB in one medium run. It is cumulative process RSS, not isolated index memory. |
| Work | B3 examined IDs are inferred from probed-list sizes. B2 reports returned candidates tested against the predicate, excluding IVF traversal work. |
| Timing | Small has 40 timed searches per method and scenario. Medium has 10. The limited medium sample weakens p95 estimates and cross-size latency comparisons. |
| Implementation | FAISS executes native code. The PABP prototype includes Python operations. Build times and summary overhead are reported separately. |
| Metadata | Eligibility masks are synthetic. These runs do not measure a real metadata workload. |

The results support a controlled comparison on the measured workloads. Repeat runs with more queries and independent repetitions before making strong timing claims. The submitted report still needs a concise explanation of the measured trade-offs and evidence-supported lessons. See [requirements](REQUIREMENTS.md) and [attribution](ATTRIBUTION.md).

## Reproduce the tables and figures

```bash
python -m pip install -r requirements-analysis.txt
python scripts/visualize_results.py
python scripts/visualize_results.py --input results_published/categorical/measurements.csv --output results_published/categorical
```

The script reads the published measurements and creates a reference CSV and three figures per profile. For a completed prefix campaign, `plot_scalability.py` draws 2×3 SVG comparisons across sizes and all four methods. The historical experiments were executed with Git commit `cff7474` and the settings in `configs/local_evaluation.json` and `configs/medium_evaluation.json`. Raw per-query records and original run manifests remain in the original experiment workspace and are not included in the published repository.
