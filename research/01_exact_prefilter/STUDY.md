# B1 · Exact pre-filter study

Location `research/01_exact_prefilter/` · [Research guide](../RESEARCH_CATALOG.md) · [Code guide](../../src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md)

In Filters → B1, change the allowed collection and compare the full eligible set with the exact top-k. [Interactive lecture](../04_pabp/learning/kmeans-ivf-pabp-lecture.html#b1) · [Stage diagram](../../research/05_comparison/architecture/figures/exact_prefilter_stages.svg)

For query $q$, let $E$ be the eligible row IDs. B1 computes the score of every $x_i$ in $E$ and returns the best $\min(k, |E|)$ under the requested metric. An exact target controls for incomplete IVF routing and truncated candidate pools. This is the ground truth for filtered recall. The benchmark independently checks the first exact query per predicate in float64. [Li et al., *Attribute Filtering in Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2508.16263) · [Douze et al., *The Faiss library*](https://arxiv.org/abs/2401.08281)

## Why this baseline

Scoring costs $\Theta(|E|d)$ scalar-coordinate work for $d$ dimensions. The implementation sorts the eligible scores with a row-ID secondary key, adding a comparison-order term that grows up to $O(|E|\log |E|)$. Chunking limits intermediates used to form distances. It leaves the number of scored rows unchanged. The benchmark prepares the eligible positions before the timed call. Predicate construction and database I/O have different cost models.

For 250k SIFT rows at 1% random eligibility, B1 scores 2,500 vectors per call and has 0.223 ms p50. For the identical SIFT predicate, B3 and B4 achieve recall 0.882. The role of B1 is to provide the exact reference and expose the cost of exhaustively scoring that eligible set. Narrow predicates can make B1 competitive and its exact recall remains valuable for that choice. [Reference archive and comparison](../05_comparison/results/RECORDED_EXPERIMENTS.md)

## Dataset-specific experimental results

[SIFT](sift_128/B1_SIFT_128_RESULTS.md) · [GIST](gist_960/B1_GIST_960_RESULTS.md) · [Deep](deep_96/B1_DEEP_96_RESULTS.md) · [GloVe](glove_100/B1_GLOVE_100_RESULTS.md) · [Cohere Wikipedia](cohere_wikipedia/B1_COHERE_WIKIPEDIA_RESULTS.md)
