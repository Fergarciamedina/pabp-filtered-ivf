# KNN reference results on SIFT

Dataset family: Image descriptors. Vector dimension: 128. Distance: L2.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [KNN_SIFT_128_REFERENCE.csv](KNN_SIFT_128_REFERENCE.csv).

The shared method comparison is in [the SIFT results](../../05_comparison/results/scalability_5sizes/by_dataset/sift_128/SIFT_128_METHOD_COMPARISON.md). See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
