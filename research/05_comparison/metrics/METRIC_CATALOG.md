# Shared metric catalog

The evaluator records one result per method, query and timed repetition. The functions and outputs are shared across B1–B4; method-specific work counters are interpreted according to each method's contract.

| Metric | Input | Output | Calculation and scope |
|---|---|---|---|
| Recall@10 | Method result IDs and exact filtered reference IDs for the same query | Fraction in `[0,1]` | `|result ∩ truth| / min(k, eligible_count)`. B1–B4 use the exact filtered KNN reference. |
| Completeness | Number of result IDs and `min(k, eligible_count)` | Fraction in `[0,1]` | `returned_count / min(k, eligible_count)`. |
| p50/p95 latency | Per-query elapsed milliseconds and repetitions | Percentile milliseconds | Summarized separately for each method and scenario. |
| Sequential QPS | Timed search count and sum of search latency | Queries per second | `1000 × timed_searches / sum(latency_ms)`. This is sequential, not concurrent throughput. |
| IDs examined | Method-specific row/candidate counter | Mean count per query | B1 counts scored eligible rows; B2 counts shortlist entries checked; B3 estimates rows in probed lists; PABP counts inspected rows in surviving blocks. Definitions differ and should not be treated as identical work units. |
| Blocks skipped | PABP skipped and visited block counts | Count and fraction | `blocks_skipped / blocks_visited`; only PABP has this measure. |
| Build time | Timers around shared IVF and method-specific preparation | Seconds | Report IVF build, list-copy, bitmap preparation and PABP summary construction separately. |
| Memory | Peak process RSS and structure sizes | Bytes | RSS describes the process peak; serialized IVF, IDs, bitmap, categories and PABP summaries are reported as separate payloads or estimates. |

## Plot design

| Question | X axis | Y axis | Series or panels |
|---|---|---|---|
| Does search latency grow with the base? | Indexed vectors `N` | p50 and p95 latency | B1–B4; same dataset, selectivity, distribution and settings. |
| Does filtering change speed or quality? | Selectivity (log scale) | Latency, Recall@10 or completeness | B1–B4; separate random and vector-correlated metadata. |
| How much pruning does PABP achieve? | Selectivity or block size `B` | Block-skip fraction | PABP only; split random and correlated placement. |
| How do setup costs scale? | Indexed vectors `N` | Build seconds or memory bytes | IVF and method-specific components shown separately. |

The metric definitions live here; shared scalar formulas are implemented in [`core.py`](core.py). Per-query measurement is in [`benchmark_cases.py`](../benchmark_cases.py), aggregation is in [`summarize.py`](../summarize.py), and independent result checking is in [`audit_results.py`](../audit_results.py). [`summarize_knn_reference.py`](../summarize_knn_reference.py) reports the ground-truth scan cost separately from method rankings. [`summarize_runtime.py`](../summarize_runtime.py) recovers recorded query/build timings and the campaign's approximate wall-time span. The exact KNN reference is in [`research/00_knn_reference/`](../../00_knn_reference/STUDY.md). Per-method semantics are documented in [method contracts](../METHOD_CONTRACTS.md).
