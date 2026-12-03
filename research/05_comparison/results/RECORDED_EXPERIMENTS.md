# Recorded PABP experiments

Location `research/05_comparison/results/` · [Four-method comparison guide](../FOUR_METHOD_COMPARISON_GUIDE.md)

The archived runs retain method summaries, paired bitmap/PABP comparisons, per-query CSVs and per-case manifests. Local absolute paths were reduced to filenames for portability. Data and code hashes, settings, timings and returned IDs are preserved.

## Result campaigns

`scalability_5sizes/` contains the main campaign and `sweep/` contains parameter-sensitivity work. `pabp_ablation/` records a separate SIFT follow-up. It compares the same PABP search path with and without block skipping, profiles search stages, and records three repeats of the paired run. Older detailed runs and the prior reference campaign are kept in the ignored local archive.

| Campaign | Question | Design | Location and role |
|---|---|---|---|
| Prior reference comparison | How do B1–B4 compare at fixed settings? | 100k and 250k rows; 100 queries; three repetitions; 80 scenarios. B1 supplied the exact filtered reference. | `local_archive/reference/`; historical and excluded from Git. It has no separate full-base KNN records. |
| Prior parameter sweep | How do search settings affect the methods? | 100k and 250k rows; 4 queries; two repetitions; 560 scenarios. Varied `nprobe`, block size and B2 candidate budget. | [`sweep/campaign_summary/`](sweep/campaign_summary/ANALYSIS.md), with its detailed ZIP inside `sweep/`. Earlier sensitivity results; timing evidence is exploratory. |
| Five-size scalability | How do methods change as each dataset grows? | Five datasets; 50k–250k in five sizes; 100 queries; three repetitions; 200 scenarios. Fixed `nprobe=8`; separately recorded exhaustive KNN reference. | [`scalability_5sizes/`](scalability_5sizes/CAMPAIGN_MAP.md). Current main scalability and metadata-distribution results. |
| Five-size `nprobe` sweep | How does IVF search breadth affect B2–B4 at each size? | Five datasets and sizes; `nprobe=4` and `16`; 100 queries; three repetitions. The existing `nprobe=8` results are referenced from the five-size campaign. | [`sweep/nprobe_5sizes_4_16/`](sweep/nprobe_5sizes_4_16/campaign_summary/ANALYSIS.md). Focused sensitivity campaign. |
| SIFT pruning ablation and repeats | How much does enabling block skipping change the same search path? | SIFT at 250k rows, 100 queries, three repetitions, both metadata layouts, and a 1% filter. One original run plus three fresh processes. | [`pabp_ablation/`](pabp_ablation/PABP_ABLATION.md). Per-query timings and block work. |

The old reference campaign is local-only. The earlier parameter sweep remains available as supporting evidence, but its B1-based reference is distinct from the independent full-base KNN records in the current campaigns.

| Archive | Scenarios | Queries per family | Repetitions | Recorded revision and configuration |
| --- | ---: | ---: | ---: | --- |
| [`sweep/parameter_sweep_2sizes.zip`](sweep/parameter_sweep_2sizes.zip) | 560 | 4 | 2 | `a537a5d` · [Parameter sweep](../configs/scalability_validation.json) |

The parameter sweep evaluated all five families at 100k and 250k with 50%, 10%, 1%, and 0.1% selectivity and both metadata distributions. It varies one of `nprobe`, PABP block size or B2 candidate budget at a time. Runtime and input provenance are recorded per case.

## Figures and tables

The figures compare all four methods at the shared reference settings. The plots from the sweep archive use its reference settings too. The archive contains the additional parameter settings and their measured results.

| Run | Figures | Table |
| --- | --- | --- |
| Prior 100-query reference | Kept in the ignored local archive | Not shown as current GitHub evidence |
| Prior parameter sweep | [Figures](sweep/figures/) | [Reference-setting comparison CSV](sweep/reference_comparison.csv) · [Detailed archive](sweep/parameter_sweep_2sizes.zip) |
| Five-size scalability | [Figures by metadata distribution](scalability_5sizes/across_datasets/figures/FIGURE_INDEX.md) | [Campaign map](scalability_5sizes/CAMPAIGN_MAP.md) · [Five-dataset comparison](scalability_5sizes/across_datasets/FIVE_DATASET_COMPARISON.md) |
| Five-size `nprobe` sweep | See campaign folder | Metrics for `nprobe=4` and `16`; `nprobe=8` is linked to the five-size anchor |

## Version-controlled result artifacts

The campaign summaries, figures, plans and audits are tracked, along with the SIFT ablation records. The old reference campaign, unpacked query-level suites, and legacy archive are grouped under `results/local_archive/`, which `.gitignore` excludes entirely.

| Campaign | Curated summary | Detailed query-level run |
|---|---|---|
| Prior 100-query reference | Local-only at `local_archive/reference/` | Local-only at `local_archive/reference_100q.zip` |
| Prior parameter sweep | [Campaign summary](sweep/campaign_summary/) | [Recorded archive](sweep/parameter_sweep_2sizes.zip) |
| Five-size `nprobe` sweep | [Campaign summary](sweep/nprobe_5sizes_4_16/) | Detailed suite is local-only under `local_archive/suites/` |

The parameter-sweep ZIP preserves per-query CSVs, returned IDs, manifests and suite summaries; it is not code or raw embedding data. The old reference ZIP is kept beside its extracted campaign under `local_archive/`. All detailed suites and the old project results archive are in that one ignored local folder. Raw source datasets remain outside the repository.

## Five-size scalability campaign

The current implementation was run on all five families at 50k, 100k, 150k, 200k and 250k indexed rows. Each size used the same 100 held-out queries, three timed repetitions, 50%, 10%, 1% and 0.1% selectivities, and random and vector-correlated labels. This gives 200 scenarios and 800 method summaries. The exhaustive KNN reference scored every row for each query and size, then applied each predicate to form exact filtered top-10 ground truth. Its cost is summarized separately; KNN is not a fifth competing method.

| Artifact | Contents |
| --- | --- |
| [Campaign summary](scalability_5sizes/campaign_summary/) | Resolved plan, method summaries, B3/B4 paired comparisons, correctness audit, KNN scan-cost summary and [runtime/hardware record](scalability_5sizes/campaign_summary/RUNTIME_AND_HARDWARE.md). |
| [Figures](scalability_5sizes/across_datasets/figures/FIGURE_INDEX.md) | Random and correlated plots are in separate folders; shared build and memory plots are grouped separately. |
| [Per-dataset results](scalability_5sizes/CAMPAIGN_MAP.md) | Follow dataset → metadata distribution → method comparison and KNN reference. |
| Detailed local run | `results/local_archive/suites/knn_scalability_5sizes_v2/`; query-level result IDs and KNN reference rows are kept locally and ignored by Git. |

The independent audit recomputed 240,000 recall and completeness records and checked 60,000 B3/B4 query pairs. All B3/B4 pairs had equivalent scores within the benchmark tolerance; 59,997 returned identical ID sets. The other three differed only in tied-score IDs. The independent float64 spot check passed for the first query of all 200 scenarios.

## Audit and regenerate plots

Install the experiment dependencies and run these commands from the repository root. They read the recorded results without acquiring source embeddings.

```bash
python -m pip install -r research/05_comparison/requirements.txt
python -m zipfile -e research/05_comparison/results/sweep/parameter_sweep_2sizes.zip research/05_comparison/results/local_archive/extracted
python research/05_comparison/audit_results.py --suite research/05_comparison/results/local_archive/extracted/validation_by_n_current
python research/05_comparison/visualize_results.py --suite research/05_comparison/results/local_archive/extracted/validation_by_n_current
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

New benchmark runs go under `research/05_comparison/results/local_archive/suites/`; extracted archives go under `results/local_archive/extracted/`. Both are ignored by Git. The tracked parameter ZIP preserves the earlier sensitivity measurements and manifests.
