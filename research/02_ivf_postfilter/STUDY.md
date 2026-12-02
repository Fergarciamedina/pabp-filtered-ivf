# B2 · IVF post-filter study

Location `research/02_ivf_postfilter/` · [Research guide](../RESEARCH_CATALOG.md) · [Code guide](../../src/02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md)

In Filters → B2, vary the shortlist budget and inspect which eligible neighbors fall outside the pool. [Interactive lecture](../04_pabp/learning/kmeans-ivf-pabp-lecture.html#b2) · [Stage diagram](../../research/05_comparison/architecture/figures/ivf_postfilter_stages.svg)

Search the chosen IVF lists without eligibility constraints, keep up to $C$ ranked candidates and filter them by row ID. This represents a query plan that can reuse an unmodified ANN index and apply a structured predicate at the application layer. It tests whether late filtering can deliver enough results with a bounded candidate pool. [Li et al., *Attribute Filtering in Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2508.16263) · [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

## Budget and starvation

If the first $C$ eligible flags were independent Bernoulli draws with probability $s$, the expected number of survivors would be $Cs$. Under a uniformly random exact-cardinality filter on $N$ rows, the count instead follows a hypergeometric law with $m$ eligible rows and pool size $C$. Its expectation is $Cm/N$. Actual pool coverage also depends on query location, the lists probed and any projection correlation. Even a sufficiently large pool cannot recover neighbors in unopened lists.

At 1% random eligibility, a pool of 100 has an expected one eligible row under that simple model. In the recorded 250k SIFT reference case, B2 completeness and recall are both 0.116 with p50 0.180 ms. The short sensitivity sweep varied $C$ over 100, 1,000 and 10,000 to test the coverage and latency trade-off. B2's reported candidates checked exclude the internal IVF scan. [Reference and sweep archives](../05_comparison/results/RECORDED_EXPERIMENTS.md)

## Dataset-specific experimental results

[SIFT](sift_128/B2_SIFT_128_RESULTS.md) · [GIST](gist_960/B2_GIST_960_RESULTS.md) · [Deep](deep_96/B2_DEEP_96_RESULTS.md) · [GloVe](glove_100/B2_GLOVE_100_RESULTS.md) · [Cohere Wikipedia](cohere_wikipedia/B2_COHERE_WIKIPEDIA_RESULTS.md)
