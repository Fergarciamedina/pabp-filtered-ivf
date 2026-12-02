# Project scope and evidence

This note maps the project's stated evaluation scope to the recorded experiments. It keeps unresolved differences visible so final claims stay tied to measured evidence.

| Stated scope | Recorded evidence | Reporting note |
|---|---|---|
| Evaluate five vector families | SIFT, GIST, Deep, GloVe and Cohere Wikipedia appear in the reference and sensitivity campaigns. | The common campaigns use nested 100k and 250k prefixes; these are subsets of the source datasets. |
| Compare B1 exact pre-filter, B2 IVF post-filter, B3 FAISS bitmap and B4 PABP | All four methods run with shared vectors, queries, metric and predicate per scenario. | B1 supplies the exact filtered reference. |
| Vary metadata selectivity and placement | Random and vector-correlated eligibility at 50%, 10%, 1% and 0.1%. | These labels are generated workload metadata, not source-dataset fields. |
| Report retrieval quality and systems cost | Recall@10, completeness, p50/p95 latency, QPS, work counters, build time, RSS and summary storage appear in the result records. | The sensitivity sweep has four queries per family and two timed repetitions; treat it as a parameter study, not a high-precision tail-latency estimate. |
| Vary IVF and PABP settings | The recorded sensitivity campaign varies `nprobe`, block size and B2 candidate budget around a reference configuration. | Attribute each comparison to its recorded configuration. |
| Explore metadata-aware ordering | PABP currently preserves IVF list order and summarizes consecutive blocks. | Ordering by metadata is not included in the recorded experiments; do not claim that it was evaluated. |
| Cohere vector dimension | The evaluated Cohere Embed V3 source uses 1,024-dimensional vectors. | An earlier project description listed 768 dimensions; use the measured source's 1,024 dimensions in current project materials. |
| Query coverage | The recorded reference uses 100 queries per family, and the sensitivity campaign uses four. | An older planning document proposed 1,000 queries. Report the actual counts and distinguish campaigns. |

An earlier design note also describes progressive recovery and an adaptive baseline. Those mechanisms are not part of the current four-method implementation or the recorded comparison. Keep that note as historical planning context rather than describing those mechanisms as evaluated.

Sources: the [dataset inventory](DATASETS.md), [experimental protocol](BENCHMARK_PROTOCOL.md), [recorded measurements](results/RECORDED_EXPERIMENTS.md) and [experimental rationale](EXPERIMENTAL_RATIONALE.md).
