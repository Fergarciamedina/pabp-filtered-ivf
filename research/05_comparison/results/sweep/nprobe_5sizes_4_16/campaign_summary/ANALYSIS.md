# Five-size nprobe sweep results

The sweep ran B2 IVF post-filter, B3 FAISS bitmap and B4 PABP at `nprobe=4` and `16`. It covered five datasets, five indexed sizes, both metadata distributions and four selectivities, producing 1200 method summaries across 400 new scenarios. Each setting used 100 held-out queries and three repetitions.

The `nprobe=8` anchor was not rerun or copied into the CSV. Figures join its existing B2–B4 rows from the main [five-size scalability summary](../../../scalability_5sizes/campaign_summary/suite_summary.csv). B1 and exact KNN do not vary with `nprobe`; the run's exact KNN reference supplies the filtered ground truth for Recall@10, and B1 checks the same exact filtered result. Full-base score scans and B1 samples are shared across the matching probe settings in the benchmark run.

The detailed run and per-query IDs are in the ignored local suite `results/local_archive/suites/nprobe_5sizes_4_16/`. The curated [B2–B4 table](nprobe_4_16_methods.csv) has only the new probe values. Dataset/distribution views are under `../by_dataset/`; [figures](../across_datasets/figures/FIGURE_INDEX.md) show the 1% selectivity reference slice, while the CSV includes every configured selectivity.

The index and block build parameters remain fixed at `nlist=128`, block size 64 and candidate budget 100. Build time and memory are therefore reported with the main scalability results, not repeated as nprobe outcomes.

## Measured 1% selectivity comparison

The table reports the median across 25 scenario-level summaries per distribution (five datasets × five indexed sizes). Recall is each scenario's mean over its 100 queries; p50 is the recorded per-scenario query-latency median. The `nprobe=8` rows reuse the existing scalability campaign.

| Metadata | Method | nprobe | Median Recall@10 | Median p50 (ms) |
|---|---|---:|---:|---:|
| random | IVF post-filter | 4 | 0.107 | 0.0883 |
| random | IVF post-filter | 8 | 0.105 | 0.1757 |
| random | IVF post-filter | 16 | 0.106 | 0.2564 |
| random | FAISS bitmap | 4 | 0.577 | 0.0164 |
| random | FAISS bitmap | 8 | 0.766 | 0.0271 |
| random | FAISS bitmap | 16 | 0.908 | 0.0399 |
| random | PABP | 4 | 0.577 | 0.0798 |
| random | PABP | 8 | 0.766 | 0.1504 |
| random | PABP | 16 | 0.908 | 0.2613 |
| correlated | IVF post-filter | 4 | 0.069 | 0.0877 |
| correlated | IVF post-filter | 8 | 0.068 | 0.1777 |
| correlated | IVF post-filter | 16 | 0.069 | 0.2572 |
| correlated | FAISS bitmap | 4 | 0.392 | 0.0157 |
| correlated | FAISS bitmap | 8 | 0.506 | 0.0244 |
| correlated | FAISS bitmap | 16 | 0.680 | 0.0371 |
| correlated | PABP | 4 | 0.392 | 0.0416 |
| correlated | PABP | 8 | 0.506 | 0.0791 |
| correlated | PABP | 16 | 0.680 | 0.1431 |

Increasing `nprobe` raised median recall for B3 and PABP in both metadata distributions, while their median p50 latency also increased. B2 recall stayed near 0.1 for random metadata and 0.07 for correlated metadata across the three probe values. These are medians across scenario summaries, not pooled query-level estimates; consult the per-scenario CSVs for dataset- and size-specific results.
