# B3 · FAISS bitmap study

Location `research/03_faiss_bitmap/` · [Research guide](../RESEARCH_CATALOG.md) · [Code guide](../../src/03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md)

In Filters → B3, select an ID to see the byte and bit lookup, then compare row checks with PABP. [Interactive lecture](../04_pabp/learning/kmeans-ivf-pabp-lecture.html#b3) · [Stage diagram](../../research/05_comparison/architecture/figures/faiss_bitmap_stages.svg)

Build one eligibility bit per row and pass it to native FAISS as an `IDSelectorBitmap`. For zero-based row ID $i$, little-endian packing reads byte $\lfloor i/8\rfloor$ and bit $i\bmod 8$. The payload is $\lceil N/8\rceil$ bytes for $N$ rows. This is the closest comparison for PABP because both check eligibility before vector scoring and use the same IVF routing. [Douze et al., *The Faiss library*](https://arxiv.org/abs/2401.08281) · [FAISS search parameters and ID selectors](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query) · [Li et al., filtered ANN study](https://arxiv.org/abs/2508.16263)

## Cost and evidence

Prepared bitmap membership requires constant work per checked ID. The benchmark estimates membership checks with the sum of the selected list lengths. The native scanner can avoid distance calculations for rejected rows. A selective predicate can reduce scoring while the scanner still examines row IDs in all probed lists.

For the reference SIFT case at 250k rows and 1% random eligibility, the bitmap uses 31,250 payload bytes and averages 18,563 estimated ID checks. B3 reaches recall 0.882 at p50 0.030 ms. PABP returns the same ID sets with fewer row checks and p50 0.182 ms in that case. These timing values measure FAISS and the Python/NumPy prototype as implemented. They do not isolate the contribution of individual machine instructions, cache behavior or Python dispatch. [Reference archive](../05_comparison/results/RECORDED_EXPERIMENTS.md)

## Dataset-specific experimental results

[SIFT](sift_128/B3_SIFT_128_RESULTS.md) · [GIST](gist_960/B3_GIST_960_RESULTS.md) · [Deep](deep_96/B3_DEEP_96_RESULTS.md) · [GloVe](glove_100/B3_GLOVE_100_RESULTS.md) · [Cohere Wikipedia](cohere_wikipedia/B3_COHERE_WIKIPEDIA_RESULTS.md)
