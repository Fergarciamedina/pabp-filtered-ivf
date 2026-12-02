# KNN reference results on Deep

Dataset family: Learned image features. Vector dimension: 96. Distance: Inner product on normalized vectors.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [KNN_DEEP_96_REFERENCE.csv](KNN_DEEP_96_REFERENCE.csv).

The shared method comparison is in [the Deep results](../../05_comparison/results/scalability_5sizes/by_dataset/deep_96/DEEP_96_METHOD_COMPARISON.md). See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
