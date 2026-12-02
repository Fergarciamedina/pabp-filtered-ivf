# Recorded PABP experiments

Location `research/05_comparison/results/` · [Four-method comparison guide](../FOUR_METHOD_COMPARISON_GUIDE.md)

Both archives contain all method summaries, paired bitmap/PABP comparisons, raw query CSVs, and per-case manifests. Local absolute paths were reduced to filenames for portability. The data and code hashes, recorded settings, timing, and row IDs are preserved.

| Archive | Scenarios | Queries per family | Repetitions | Recorded revision and configuration |
| --- | ---: | ---: | ---: | --- |
| [reference_100q.zip](reference_100q.zip) | 80 | 100 | 3 | `2e10502` · [Reference settings](../configs/scalability_100q.json) |
| [parameter_sweep.zip](parameter_sweep.zip) | 560 | 4 | 2 | `a537a5d` · [Parameter sweep](../configs/scalability_validation.json) |

Both runs evaluated SIFT, GIST, Deep, GloVe and Cohere Wikipedia at 100k and 250k indexed rows. Each uses 50%, 10%, 1%, and 0.1% selectivity with random and projection-correlated eligibility. The sweep starts at the reference setting and varies one of `nprobe`, PABP block size, or B2 candidate budget at a time. Tests ran on an Apple M4 MacBook Air with 16 GB unified memory and one FAISS and numeric-library thread. Runtime and input provenance are recorded per case.

## Figures and tables

The figures compare all four methods at the shared reference settings. The plots from the sweep archive use its reference settings too. The archive contains the additional parameter settings and their measured results.

| Run | Figures | Table |
| --- | --- | --- |
| 100-query reference | [All figures](reference/figures/) · [250k trade-offs](reference/figures/n250000_method_tradeoffs.svg) | [Reference comparison CSV](reference/reference_comparison.csv) |
| Parameter sweep | [All figures](sweep/figures/) · [250k trade-offs](sweep/figures/n250000_method_tradeoffs.svg) | [Sweep reference comparison CSV](sweep/reference_comparison.csv) |
| Five-size scalability | [Across-dataset figures](scalability_5sizes/across_datasets/figures/) | [Five-dataset comparison](scalability_5sizes/across_datasets/FIVE_DATASET_COMPARISON.md) |

## Version-controlled result artifacts

The reference and sweep folders contain the figures, comparison tables, recorded ZIP archives and curated campaign summaries. The summary folders include the method-level CSV, paired B3/B4 CSV, correctness audit, resolved campaign plan and analysis note. These files are small enough to review and track with the repository.

| Campaign | Curated summary | Detailed query-level run |
|---|---|---|
| 100-query reference | [Campaign summary](reference/campaign_summary/) | [Recorded archive](reference_100q.zip) |
| Parameter sweep | [Campaign summary](sweep/campaign_summary/) | [Recorded archive](parameter_sweep.zip) |

The unpacked current runs under `results/suites/` contain per-query CSVs and checkpoints and are excluded from Git to avoid checking in tens of megabytes of duplicate detail. The ZIP files preserve the recorded detailed runs in a compact form. The older `results/legacy_archive/` is also retained locally and excluded from Git. The raw source datasets remain outside the repository.

## Five-size scalability campaign

The current implementation was run on all five families at 50k, 100k, 150k, 200k and 250k indexed rows. Each size used the same 100 held-out queries, three timed repetitions, 50%, 10%, 1% and 0.1% selectivities, and random and vector-correlated labels. This gives 200 scenarios and 800 method summaries. The exhaustive KNN reference scored every row for each query and size, then applied each predicate to form exact filtered top-10 ground truth. Its cost is summarized separately; KNN is not a fifth competing method.

| Artifact | Contents |
| --- | --- |
| [Campaign summary](scalability_5sizes/campaign_summary/) | Resolved plan, method summaries, B3/B4 paired comparisons, correctness audit, KNN scan-cost summary and [runtime/hardware record](scalability_5sizes/campaign_summary/RUNTIME_AND_HARDWARE.md). |
| [Figures](scalability_5sizes/across_datasets/figures/) | Recall, completeness, p50/p95 latency, sequential QPS, selectivity, scalability, PABP block pruning, build time and memory structure payloads, shown in dataset panels. |
| [Per-dataset results](scalability_5sizes/by_dataset/) | A separate four-method comparison table for each dataset; method-specific CSVs and explanations are linked from those pages. |
| Detailed local run | `results/suites/knn_scalability_5sizes_v2/`; query-level result IDs and KNN reference rows are kept locally and ignored by Git. |

The independent audit recomputed 240,000 recall and completeness records and checked 60,000 B3/B4 query pairs. All B3/B4 pairs had equivalent scores within the benchmark tolerance; 59,997 returned identical ID sets. The other three differed only in tied-score IDs. The independent float64 spot check passed for the first query of all 200 scenarios.

## Audit and regenerate plots

Install the experiment dependencies and run these commands from the repository root. They read the recorded results without acquiring source embeddings.

```bash
python -m pip install -r research/05_comparison/requirements.txt
python -m zipfile -e research/05_comparison/results/reference_100q.zip research/05_comparison/results/extracted
python -m zipfile -e research/05_comparison/results/parameter_sweep.zip research/05_comparison/results/extracted

for suite in heldout_100q validation_by_n_current; do
  python research/05_comparison/audit_results.py --suite "research/05_comparison/results/extracted/$suite"
  python research/05_comparison/visualize_results.py --suite "research/05_comparison/results/extracted/$suite"
done
```

The audit should recompute 96,000 result records with 24,000 identical B3/B4 ID sets for the reference run, and 17,920 records with 4,480 identical B3/B4 ID sets for the sweep. Per-method metrics are in `suite_summary.csv`. The visualizer writes figures and the reference CSV under each suite's `comparison/` directory. Use the [reproduction commands](../REPRODUCTION_GUIDE.md) to obtain data and run a new campaign.

## Compare the four methods

An example from the reference run holds the SIFT prefix at 250k, the random filter at 1%, and uses eight probes, 64-row blocks and a 100-candidate post-filter budget. These are means or percentiles over 300 timed calls per method, using 100 distinct queries.

| Method | Recall@10 | Completeness | p50 (ms) |
| --- | ---: | ---: | ---: |
| B1 Exact pre-filter | 1.000 | 1.000 | 0.223 |
| B2 IVF post-filter | 0.116 | 0.116 | 0.180 |
| B3 FAISS bitmap | 0.882 | 1.000 | 0.030 |
| B4 PABP | 0.882 | 1.000 | 0.182 |

Under the reference settings, the comparison covers 80 cases. B3 had a lower per-case p50 in all 80. At 0.1% selectivity, PABP's median fraction of skipped blocks was 94.0% with random metadata and 96.1% with projection-correlated metadata. The short sweep found 15 per-case PABP timing wins with Recall@10 at or below 0.15. It serves as a sensitivity study. [Design and limits](../EXPERIMENTAL_RATIONALE.md)

New benchmark runs go under `research/05_comparison/results/suites/`, unpacked archives under `research/05_comparison/results/extracted/`, and custom comparisons under `research/05_comparison/results/custom/` when using the documented commands. These generated folders are ignored by Git. The tracked ZIP archives preserve the original measurements and manifests.
