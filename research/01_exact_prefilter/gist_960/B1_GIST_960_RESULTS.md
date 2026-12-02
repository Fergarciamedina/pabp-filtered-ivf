# B1 Exact pre-filter results on GIST

Dataset family: Image descriptors. Vector dimension: 960. Distance: L2.

This page records the B1 results for this dataset. The campaign uses nested indexed prefixes of 50k, 100k, 150k, 200k and 250k rows; 100 held-out queries; three timed repetitions; selectivities of 50%, 10%, 1% and 0.1%; and both random and vector-correlated metadata. All other methods use the same dataset rows, queries and predicates in the matching scenarios.

The dataset-specific measurements are in [B1_GIST_960_METRICS.csv](B1_GIST_960_METRICS.csv). Columns include Recall@10 against exact filtered KNN, completeness, p50/p95 latency, sequential QPS and method-specific work/build measurements. Read the [shared metric definitions](../../05_comparison/metrics/METRIC_CATALOG.md) for formulas and counter semantics.

The same-dataset four-method comparison is split by metadata distribution: [random](../../05_comparison/results/scalability_5sizes/by_dataset/gist_960/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/gist_960/correlated/DISTRIBUTION_RESULTS.md). The [dataset comparison index](../../05_comparison/results/scalability_5sizes/by_dataset/gist_960/GIST_960_METHOD_COMPARISON.md) links both. The reusable implementation is documented in [the code guide](../../../src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md); the method study is [here](../STUDY.md).
