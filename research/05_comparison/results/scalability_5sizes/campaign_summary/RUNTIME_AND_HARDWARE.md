# Runtime and hardware record

## Machine and software

The campaign ran on a MacBook Air (Mac16,12) with an Apple M4, 10 CPU cores (4 performance and 6 efficiency) and 16 GB unified memory. It ran macOS 27.2.1, Python 3.11.17, FAISS 1.8.0 and NumPy 1.26.4. FAISS and the numeric libraries were limited to one thread. At planning time the process reported about 4.69 GB available memory and 31.25 GB free disk. The largest process RSS recorded in the case manifests was about 3.03 GB. See [`machine.json`](machine.json) for the recorded values.

## Recorded phase timings

| Phase | Count | Accumulated time | Meaning |
|---|---:|---:|---|
| Exhaustive KNN reference | 5,000 unique query/base/distribution scans | 156.23 s (2 min 36 s) | Full-base score scan plus filtered top-k selection. Scores were reused across the four selectivity masks. |
| B1 exact pre-filter query calls | 60,000 | 388.07 s (6 min 28 s) | Sum of measured call latencies; mean 6.47 ms per call. |
| B2 IVF post-filter query calls | 60,000 | 29.97 s | Sum of measured call latencies; mean 0.500 ms per call. |
| B3 FAISS bitmap query calls | 60,000 | 10.85 s | Sum of measured call latencies; mean 0.181 ms per call. |
| B4 PABP query calls | 60,000 | 49.39 s | Sum of measured call latencies; mean 0.823 ms per call. |
| Shared IVF index builds | 50 | 6.12 s | Deduplicated across the four selectivities that share each dataset/size/distribution index. |
| IVF list-ID copies | 50 | 0.012 s | Shared index list extraction. |
| PABP summary builds | 50 | 0.029 s | Deduplicated across selectivities. |
| Bitmap preparation | 200 | 0.0027 s | One per dataset/size/distribution/selectivity mask. |
| Categorical metadata preparation | 50 | 0.142 s | One per dataset/size/distribution. |

The 5,000 unique KNN scans break down evenly as 1,000 scans per dataset (five sizes × two distributions × 100 queries):

| Dataset | Unique KNN scans | Total measured time | Mean per scan |
|---|---:|---:|---:|
| SIFT | 1,000 | 12.62 s | 12.6 ms |
| GIST | 1,000 | 81.72 s | 81.7 ms |
| Deep | 1,000 | 8.51 s | 8.5 ms |
| GloVe | 1,000 | 9.39 s | 9.4 ms |
| Cohere Wikipedia | 1,000 | 43.98 s | 44.0 ms |

GIST and Cohere take longer per scan because their vectors have 960 and 1,024 dimensions, respectively. The four selectivities each have a reference-result row, but their scans reuse the same full-base scores; they are not four additional full-base scans.

Query-latency sums count only the timed calls. They exclude warmups and work outside each timer. These are the measured compute times we can report; this campaign did not retain a reliable wall-clock duration. The build sums deduplicate values repeated in scenario manifests; they must not be obtained by summing every row of `suite_summary.csv`.

The campaign contains 200 scenarios: five datasets × five indexed sizes × two metadata distributions × four selectivities. Each method has 60,000 timed calls (100 queries × three repetitions × 200 scenarios). KNN has 20,000 scenario-level reference rows, but only 5,000 unique full-base score scans because one score vector serves four selectivities.

## Earlier campaigns

The earlier 100-query reference run used B1–B4 on the same five families at 100k and 250k: 80 scenarios, 100 queries and three repetitions. The parameter sweep used B1–B4 across 560 scenarios with four queries and two repetitions while varying search parameters. Neither campaign recorded the independent full-base KNN reference added here. Their experiment designs differ from this five-size campaign, so their elapsed durations are not compared here.

## Git size

The curated campaign summary, including its CSVs and JSON, is about 1.2 MB; the 74 current SVG figures are about 10 MB. Together they are a reasonable-sized research artifact for GitHub. Detailed per-query files and returned IDs occupy about 77 MB in the local ignored suite, and source datasets remain outside the repository.

## Timing instrumentation for future runs

This campaign's runner did not write a total elapsed-time field or per-phase timers for conversion, masks, float64 audits, warmups and export. The report above preserves only measurements that can be recovered without rerunning. I updated the current runner to record UTC start/completion times, total elapsed wall time, and elapsed time for dataset staging, prefix checksums/filter-score generation, mask generation, benchmark execution and export in `progress.json`. New manifests also capture the Mac model, chip, memory and core split when `system_profiler` is available. Per-query latency and per-component build times continue to be recorded in case outputs.
