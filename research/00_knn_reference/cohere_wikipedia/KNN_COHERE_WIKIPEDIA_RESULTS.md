# KNN reference results on Cohere Wikipedia

Dataset family: Text embeddings. Vector dimension: 1024. Distance: Inner product on normalized vectors.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [KNN_COHERE_WIKIPEDIA_REFERENCE.csv](KNN_COHERE_WIKIPEDIA_REFERENCE.csv).

The shared method comparison is in [the Cohere Wikipedia results](../../05_comparison/results/scalability_5sizes/by_dataset/cohere_wikipedia/COHERE_WIKIPEDIA_METHOD_COMPARISON.md). See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
