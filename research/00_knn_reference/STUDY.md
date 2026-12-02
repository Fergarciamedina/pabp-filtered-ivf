# KNN exact reference

Location: `research/00_knn_reference/` · [Reference implementation](../../src/00_knn_reference/knn/CODE_GUIDE.md) · [Evaluation metrics](../05_comparison/metrics/METRIC_CATALOG.md)

## Role in the evaluation

The KNN reference scores every vector in the base, then applies the row-aligned metadata predicate and returns the nearest eligible top-k. It is an exhaustive full-base scan, not a fifth competing method. B1–B4 remain the evaluated methods.

The filter is still part of the requested result. A global top-k with no predicate would not be a valid ground truth for filtered Recall@10: it could omit eligible neighbors that rank below ineligible global neighbors. The reference therefore scans all vectors before eligibility selection, which provides an independent check of B1's exact filtered top-k.

## Cost and interpretation

The reference scores `N × d` coordinates per query, regardless of selectivity. This costs more than B1 when the filter is selective, because B1 scores only eligible vectors. The KNN reference is used to validate filtered result IDs and calculate filtered Recall@10; its full-scan latency is not mixed into the B1–B4 comparison plots.

For deterministic tie handling, the reference and B1 use the shared metric and ascending internal row ID as a tie breaker. The benchmark records KNN reference IDs per query and checks that B1 returns the same exact filtered result. The independent float64 spot check remains an additional numerical validation.

## Dataset-specific reference results

[SIFT](sift_128/KNN_SIFT_128_RESULTS.md) · [GIST](gist_960/KNN_GIST_960_RESULTS.md) · [Deep](deep_96/KNN_DEEP_96_RESULTS.md) · [GloVe](glove_100/KNN_GLOVE_100_RESULTS.md) · [Cohere Wikipedia](cohere_wikipedia/KNN_COHERE_WIKIPEDIA_RESULTS.md)
