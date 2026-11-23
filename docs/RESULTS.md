# Experimental results

| Run | Indexed counts per family | Query protocol | Coverage |
| --- | --- | --- | --- |
| CPU validation on Apple M4 | 100k and 250k | 4 queries × 2 timed repetitions | 560 completed scenarios across all five families |
| Full CPU campaign | 100k, 250k, 500k and 1M. Cohere caps at 600k. | 100 queries × 3 timed repetitions | 1,120 planned scenarios, pending |

The validation uses the reusable categorical-bitset implementation and the same queries at both indexed counts within each dataset family. The measurements describe the validated workloads. Eight timed calls per method and scenario limit the precision of p95 latency. The full campaign is required for conclusions about performance at higher indexed counts. [Evaluation protocol](EXPERIMENTS.md)

## Four-method comparison

Each cell is **filtered Recall@10 / median latency in milliseconds**. This slice uses 250,000 indexed vectors, random metadata, 1% selectivity, `nprobe=8`, `block_size=64` and a B2 candidate budget of 100.

| Family | B1 Exact | B2 Post-filter | B3 Bitmap | B4 PABP |
| --- | ---: | ---: | ---: | ---: |
| SIFT | 1.000 / 0.2314 | 0.100 / 0.1667 | 0.925 / 0.0266 | 0.925 / 0.1768 |
| GIST | 1.000 / 1.3446 | 0.125 / 1.6773 | 0.725 / 0.0984 | 0.725 / 0.3724 |
| Deep | 1.000 / 0.1674 | 0.050 / 0.1165 | 0.925 / 0.0241 | 0.925 / 0.1594 |
| GloVe | 1.000 / 0.1679 | 0.150 / 0.1431 | 0.650 / 0.0246 | 0.650 / 0.1559 |
| Cohere Wikipedia | 1.000 / 0.8712 | 0.050 / 1.0706 | 0.775 / 0.0689 | 0.775 / 0.2295 |

In this slice, B3 and B4 have identical recall and B3 has lower median latency in every family. The reference CSV includes the other selectivities, both metadata distributions, completeness, p95, QPS, IDs examined, block skipping and construction and storage measurements. [Reference CSV](../results_published/scalability_validation/reference_comparison.csv)

## Figures

| Comparison | Panel layout | SVG |
| --- | --- | --- |
| Recall and latency trade-off by method | 2 × 2 | [250k indexed vectors, random metadata](../results_published/scalability_validation/n250000_method_tradeoffs.svg) |
| Recall across indexed counts by family | 2 × 3 | [Recall by N, random metadata at 1%](../results_published/scalability_validation/recall_by_n.svg) |
| Median latency across indexed counts by family | 2 × 3 | [Latency by N, random metadata at 1%](../results_published/scalability_validation/latency_by_n.svg) |

![Recall at 100k and 250k indexed vectors for four methods and five dataset families](../results_published/scalability_validation/recall_by_n.svg)

## Correctness evidence

The audit recalculated recall and completeness from **17,920** per-query records. All **4,480** paired B3 and B4 calls returned identical ID sets. During benchmarking, an independent float64 computation checked B1's first query for each of the **80** combinations of dataset, indexed count, distribution and selectivity. The audit records the code fingerprint, input hashes and measurement settings. [Machine-readable audit](../results_published/scalability_validation/audit.json) · [Reproduction commands](REPRODUCIBILITY.md)
