# B1 Exact pre-filter results on Cohere Wikipedia

Dataset family: Text embeddings. Vector dimension: 1024. Distance: Inner product on normalized vectors.

This page records the B1 results for this dataset. The campaign uses nested indexed prefixes of 50k, 100k, 150k, 200k and 250k rows; 100 held-out queries; three timed repetitions; selectivities of 50%, 10%, 1% and 0.1%; and both random and vector-correlated metadata. All other methods use the same dataset rows, queries and predicates in the matching scenarios.

The dataset-specific measurements are in [B1_COHERE_WIKIPEDIA_METRICS.csv](B1_COHERE_WIKIPEDIA_METRICS.csv). Columns include Recall@10 against exact filtered KNN, completeness, p50/p95 latency, sequential QPS and method-specific work/build measurements. Read the [shared metric definitions](../../05_comparison/metrics/METRIC_CATALOG.md) for formulas and counter semantics.

The same-dataset four-method comparison is split by metadata distribution: [random](../../05_comparison/results/scalability_5sizes/by_dataset/cohere_wikipedia/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/cohere_wikipedia/correlated/DISTRIBUTION_RESULTS.md). The [dataset comparison index](../../05_comparison/results/scalability_5sizes/by_dataset/cohere_wikipedia/COHERE_WIKIPEDIA_METHOD_COMPARISON.md) links both. The reusable implementation is documented in [the code guide](../../../src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md); the method study is [here](../STUDY.md).
