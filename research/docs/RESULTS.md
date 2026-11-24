# Experimental results

| Run | Indexed counts per family | Query protocol | Coverage |
| --- | --- | --- | --- |
| CPU validation on Apple M4 | 100k and 250k | 4 queries × 2 timed repetitions | 560 completed scenarios across all five families |
| Full CPU campaign | 100k, 250k, 500k and 1M. Cohere caps at 600k. | 100 queries × 3 timed repetitions | 1,120 planned scenarios, pending |

The validation uses the reusable categorical-bitset implementation and the same queries at both indexed counts within each dataset family. The measurements describe the validated workloads. Eight timed calls per method and scenario limit the precision of p95 latency. The full campaign is required for conclusions about performance at higher indexed counts. [Evaluation protocol](EXPERIMENTS.md)

## Hardware and timing environment

The 560-scenario validation ran locally on a MacBook Air with an Apple M4, 10 CPU cores and 16 GB unified memory. The recorded runtime used macOS 27.2.1 (arm64), Python 3.11.17, FAISS 1.8.0 and NumPy 1.26.4. FAISS and the numeric thread settings were limited to one thread. The run audit captured the architecture and CPU count. The Mac hardware report confirmed the model, chip and memory because the run's hardware probe returned only `arm` and left RAM blank. Compare absolute latency and QPS within a hardware and runtime setting. [Run audit and versions](../results/scalability_validation/audit.json)

## From one query to the metrics

This example is the first timed repetition of SIFT query 0, the first vector in the HDF5 `test` split. The index contains the first 250,000 training vectors. Random metadata at 1% gives 2,500 eligible base rows. The reference settings are `nprobe=8`, `block_size=64` and B2 candidate budget 100. [All 32 per-query rows for this scenario](../results/scalability_validation/sift_250k_query_output.csv)

| Method | IDs returned | Hits in B1 top 10 | Recall@10 | Completeness | Latency in this call |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 · Exact pre-filter | 10 | 10 | 1.00 | 1.00 | 0.303166 ms |
| B2 · IVF post-filter | 0 | 0 | 0.00 | 0.00 | 0.153084 ms |
| B3 · FAISS bitmap | 10 | 8 | 0.80 | 1.00 | 0.024125 ms |
| B4 · PABP | 10 | 8 | 0.80 | 1.00 | 0.152167 ms |

B3 and PABP returned the same ten IDs. Eight were also in B1's top ten, so recall was `8/10` while completeness was `10/10`. PABP skipped 136 of the 245 probed blocks, or 55.5%. The scenario summary uses the eight timed calls per method for p50, p95 and QPS. [Metric formulas](FORMULAS.md#measurement-formulas)

The benchmark saves row IDs, latency, quality and work counters in each case's `raw.csv`. It saves checksums and settings in `run.json`, and aggregates the raw rows into `suite_summary.csv`. The full local validation contains 17,920 raw records across 560 case CSVs, about 3.25 MB before compression. The runner stores query embeddings once per staged dataset and keeps their provenance in the manifests. [Artifact layout](REPRODUCIBILITY.md#outputs-and-recovery)

## Measured parameter coverage

The measured-scenarios CSV has one row per completed scenario and includes the case path. Its 560 rows come from the B3–B4 measurements for the local campaign. The measurements were made using revision `a537a5d`. [Measured scenarios](../results/scalability_validation/measured_scenarios.csv)

| Parameter | Value and number of measured scenarios |
| --- | --- |
| Indexed vectors | 100,000 (280), 250,000 (280) |
| Distribution | Random (280), correlated (280) |
| Selectivity | 50%, 10%, 1%, 0.1% (140 each) |
| `nprobe` | 4 (80), 8 (400), 16 (80) |
| Block size | 32 (80), 64 (400), 128 (80) |
| B2 candidate budget | 100 (400), 1,000 (80), 10,000 (80) |
| IVF lists | 128 (560) |

For each dataset, size, distribution and selectivity, seven cases vary one of three parameters around the reference values. That gives $5\times2\times2\times4\times7=560$ cases. The reference-comparison CSV below keeps the anchor cases. The local `suite_summary.csv` contains all 2,240 method summaries. [Experimental design](EXPERIMENTS.md) · [Measurement formulas](FORMULAS.md)

| Dataset family | Cases at 100k | Cases at 250k | Planned additional sizes |
| --- | ---: | ---: | --- |
| SIFT | 56 | 56 | 500k, 1M |
| GIST | 56 | 56 | 500k, 1M |
| Deep | 56 | 56 | 500k, 1M |
| GloVe | 56 | 56 | 500k, 1M |
| Cohere Wikipedia | 56 | 56 | 500k, 600k |

### How selectivity and placement affected pruning

These are medians across ten scenarios per cell, one for each family and measured size at the reference settings. The speed ratio is median latency for B3 divided by that for B4 in each scenario, then summarized across the ten scenarios. A ratio above 1 favors B4.

| Selectivity | Blocks skipped, random | Blocks skipped, correlated | B3/B4 latency ratio, random | B3/B4 latency ratio, correlated |
| --- | ---: | ---: | ---: | ---: |
| 50% | 0.0% | 0.3% | 0.119 | 0.139 |
| 10% | 0.5% | 10.9% | 0.138 | 0.147 |
| 1% | 53.3% | 73.4% | 0.177 | 0.355 |
| 0.1% | 94.3% | 97.4% | 0.483 | 0.562 |

The correlated predicates skipped more blocks at each selectivity in this validation. B3 had lower median latency by the same aggregate comparison even at 0.1% selectivity. Each scenario includes only four distinct queries, with two timed repetitions. [Reference measurements](../results/scalability_validation/reference_comparison.csv)

## Four-method comparison

Each cell is **filtered Recall@10 / median latency in milliseconds**. This slice uses 250,000 indexed vectors, random metadata, 1% selectivity, `nprobe=8`, `block_size=64` and a B2 candidate budget of 100.

| Family | B1 Exact | B2 Post-filter | B3 Bitmap | B4 PABP |
| --- | ---: | ---: | ---: | ---: |
| SIFT | 1.000 / 0.2314 | 0.100 / 0.1667 | 0.925 / 0.0266 | 0.925 / 0.1768 |
| GIST | 1.000 / 1.3446 | 0.125 / 1.6773 | 0.725 / 0.0984 | 0.725 / 0.3724 |
| Deep | 1.000 / 0.1674 | 0.050 / 0.1165 | 0.925 / 0.0241 | 0.925 / 0.1594 |
| GloVe | 1.000 / 0.1679 | 0.150 / 0.1431 | 0.650 / 0.0246 | 0.650 / 0.1559 |
| Cohere Wikipedia | 1.000 / 0.8712 | 0.050 / 1.0706 | 0.775 / 0.0689 | 0.775 / 0.2295 |

In this slice, B3 and B4 have identical recall and B3 has lower median latency in every family. The reference CSV includes the other selectivities, both metadata distributions, completeness, p95, QPS, IDs examined, block skipping and construction and storage measurements. [Reference CSV](../results/scalability_validation/reference_comparison.csv)

## What the measured sweep answers

All five families were evaluated at both indexed counts, with four selectivities, two metadata distributions and three baselines. The validation records Recall@10, completeness, p50 and p95 latency, sequential QPS, work counters and construction overhead. The Cohere source used here has 1,024 dimensions. The proposal listed 768 for the same family. [Measured scenarios](../results/scalability_validation/measured_scenarios.csv) · [Source details](DATA_STATUS.md)

### When pruning reduced work and latency

B3 and PABP returned identical ID sets in all 4,480 paired calls. Given the same IVF lists and filter, the block summaries omit blocks with no eligible row, which preserves the eligible candidates. The reduction is in row eligibility checks. The bitmap baseline already filters IDs inside the scan.

PABP had lower p50 latency in **15 of 560 measured scenarios**. All were correlated workloads at 250k vectors in SIFT or GIST. Thirteen were at 0.1% selectivity and two at 1%. Twelve of the 15 had the reference B2 budget of 100. The other three repeat a B3/B4 configuration while varying the B2 budget. Recall in the faster cases ranged from 0 to 0.15 for both methods. For example, in the 250k GIST case at 0.1% selectivity, with 16 probed lists and blocks of 64, PABP took **0.0420 ms** at p50 and B3 took **0.0616 ms**. Both had Recall@10 of **0.025**. This shows a timing advantage in a narrow regime with little retrieval coverage. [Comparison definitions](FORMULAS.md#measurement-formulas)

### Block size changes work and overhead

The table fixes 1% selectivity, `nprobe=8` and B2 budget 100. Each cell summarizes ten cases over five families and two sizes. Ratios are medians of the case-level ratios of B3 p50 to PABP p50. A ratio above one favors PABP.

| IDs per block | Blocks skipped, random | Blocks skipped, correlated | Median summary payload | B3/PABP latency ratio, random | B3/PABP latency ratio, correlated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 72.6% | 83.1% | 44,272 bytes | 0.172 | 0.339 |
| 64 | 53.3% | 73.4% | 22,392 bytes | 0.177 | 0.355 |
| 128 | 30.3% | 61.0% | 11,452 bytes | 0.198 | 0.352 |

Smaller blocks skipped a larger share of blocks in both workloads and required more summary words. At this selectivity, none of the three aggregate comparisons favored PABP on latency. A skipped block avoids checking its IDs, while PABP still tests the summaries and processes surviving blocks. Timing also includes scoring and ranking. The comparison measures Python/NumPy PABP and native FAISS as implemented. It leaves the separate costs of dispatch, memory access, scoring and ranking unmeasured. [Engineering cost model](DESIGN_RATIONALE.md#index-and-filtering-design)

For one measured cost example, the 250k SIFT case with correlated metadata, 1% selectivity and 64-row blocks used **31,768 bytes** of presence summaries, **250,000 bytes** of category codes and **2,000,000 bytes** of copied list IDs shared by the PABP block structures. The build took **0.53 ms** for the summaries and **3.10 ms** for preparing the benchmark categories. These fields exclude Python wrapper estimates and describe different allocations and setup stages. The process peak RSS includes the rest of the workload. [Storage and build definitions](FORMULAS.md#measurement-formulas)

### IVF depth and post-filter budget

The rows are medians across the five families and two sizes at 1% selectivity with random metadata. The IVF depth comparison holds the block size at 64 and B2 budget at 100. The budget comparison holds `nprobe=8` and the block size at 64.

| Controlled change | Recall@10 | Completeness | p50 latency | Sequential QPS |
| --- | --- | --- | --- | --- |
| B3 and PABP, `nprobe` 4 → 16 | 0.588 → 0.938 for both | 1.000 at both depths for both | B3 0.0167 → 0.0435 ms. PABP 0.0819 → 0.3027 ms. | B3 55,778 → 20,208. PABP 11,590 → 3,110. |
| B2, budget 100 → 1,000 → 10,000 | 0.088 → 0.750 → 0.775 | 0.088 → 0.925 → 1.000 | 0.155 → 0.366 → 1.594 ms | 6,381 → 2,704 → 629 |

Probing more lists exposed more eligible candidates, increasing recall along with scan cost. Giving B2 a larger unfiltered pool improved the chance of returning enough eligible neighbors and increased search time. In the reference scenario at the same selectivity and distribution, B1 had perfect recall by definition. Its median of case p50 values was **0.200 ms**, versus **0.025 ms** for B3 and **0.146 ms** for PABP, with median recall **0.775** for both approximate methods.

The experiment answers where pruning reduced work on these workloads. It identifies a small set of measured latency wins with low recall. The four distinct queries per family, one seed, two indexed sizes and shared single-host execution limit any claim about a generally faster operating region or precise tail latency. [Measurement protocol](EXPERIMENTS.md#ground-truth-and-timing)

## Figures

| Comparison | Panel layout | SVG |
| --- | --- | --- |
| Recall and latency trade-off by method | 2 × 2 | [250k indexed vectors, random metadata](../results/scalability_validation/n250000_method_tradeoffs.svg) |
| Recall across indexed counts by family | 2 × 3 | [Recall by N, random metadata at 1%](../results/scalability_validation/recall_by_n.svg) |
| Median latency across indexed counts by family | 2 × 3 | [Latency by N, random metadata at 1%](../results/scalability_validation/latency_by_n.svg) |

![Recall at 100k and 250k indexed vectors for four methods and five dataset families](../results/scalability_validation/recall_by_n.svg)

## Correctness evidence

The audit recalculated recall and completeness from **17,920** per-query records. All **4,480** paired B3 and B4 calls returned identical ID sets. During benchmarking, an independent float64 computation checked B1's first query for each of the **80** combinations of dataset, indexed count, distribution and selectivity. The audit records the code fingerprint, input hashes and measurement settings. [Machine-readable audit](../results/scalability_validation/audit.json) · [Reproduction commands](REPRODUCIBILITY.md)
