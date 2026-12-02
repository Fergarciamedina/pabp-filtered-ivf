# KNN reference results on Deep

Dataset family: Learned image features. Vector dimension: 96. Distance: Inner product on normalized vectors.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [KNN_DEEP_96_REFERENCE.csv](KNN_DEEP_96_REFERENCE.csv).

The KNN scan cost is available by [random](../../05_comparison/results/scalability_5sizes/by_dataset/deep_96/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/deep_96/correlated/DISTRIBUTION_RESULTS.md) workload. See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
