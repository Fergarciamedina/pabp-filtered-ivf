# KNN reference results on GIST

Dataset family: Image descriptors. Vector dimension: 960. Distance: L2.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [KNN_GIST_960_REFERENCE.csv](KNN_GIST_960_REFERENCE.csv).

The KNN scan cost is available by [random](../../05_comparison/results/scalability_5sizes/by_dataset/gist_960/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/gist_960/correlated/DISTRIBUTION_RESULTS.md) workload. See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
