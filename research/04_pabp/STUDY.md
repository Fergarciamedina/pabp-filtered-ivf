# B4 · Predicate-Aware Block Pruning study

Location `research/04_pabp/` · [Research guide](../RESEARCH_CATALOG.md) · [Code guide](../../src/04_pabp/pabp/CODE_GUIDE.md)

In Index construction, follow IVF list order, block partitioning and summary OR. In Query time, inspect the block AND, row scoring, pruning and memory. [Interactive lecture](learning/kmeans-ivf-pabp-lecture.html#pabp) · [Stage diagram](../../research/05_comparison/architecture/figures/pabp_stages.svg)

Use the lecture guide to compare build work, summary storage and query pruning with the three baselines. [PABP interactive lecture guide](learning/LEARNING_GUIDE.md)

## Where the idea comes from

- **Coarse routing and dense vectors.** FAISS supplies IVF clustering, list assignment and query routing. `IndexIVFFlat` keeps the original vectors so the experiment can vary filtering while keeping routing and score precision comparable. [Douze et al., *The Faiss library*](https://arxiv.org/abs/2401.08281) · [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
- **Dense vectors are distinct from block pruning.** SIFT, GIST, Deep, GloVe and Cohere Wikipedia are represented as dense, fixed-width vectors in this benchmark. This describes the stored vector format; it does not assert that every coordinate is nonzero. PABP's categorical summaries are separate metadata used to skip IVF blocks, so pruning does not make the vectors sparse. The [dataset inventory](../05_comparison/DATASETS.md#what-the-vectors-represent) describes the five families.
- **One summary per block.** SEISMIC uses summaries of geometrically organized blocks for sparse retrieval. This provides a block-summary precedent, while PABP uses categorical-presence summaries over consecutive dense-IVF rows. The vector representation and the block-skipping technique are separate design choices. [Bruch et al., *Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations*](https://arxiv.org/abs/2404.18812)
- **Predicate-aware skipping.** `pg_turbovec` documents skipping an empty 32-row window in a query-specific row allowlist inside its native kernel. PABP precomputes category-presence words that can be reused when the allowed set changes. It then checks categories in survivors using Python and NumPy. [pg_turbovec filtering documentation, v2.14.0](https://pgxn.org/dist/pg_turbovec/2.14.0/docs/FILTERING.html)
- **Attribute-constrained IVF.** IVF++ is related work on IVF under attribute constraints. PABP retains the physical IVF list order and tests a fixed-width summary over one categorical column. The implementation and experimental design here study metadata placement, block size and the gap between work avoided and measured latency. [Uemura and Amagata, *IVF++*](https://doi.org/10.1109/BigData66926.2025.11402093) · [Li et al., filtered ANN study](https://arxiv.org/abs/2508.16263)

## Mechanism and proof

A category code $c$ maps to one bit at position $c$. A block $b$ stores $M_b=\bigvee_{i\in b}(1\ll c_i)$, while a query encodes its allowed categories in $A$. If $M_b\mathbin{\&} A=0$, the categories in $b$ are disjoint from the allowed set. Any eligible row in $b$ would set a shared bit, so pruning cannot remove it. The result applies inside the lists IVF chooses. A surviving block can still contain ineligible rows, so individual category checks follow the block test.

Consecutive blocks preserve the FAISS list order and avoid adding a metadata sort as a confounding design choice. One `uint64` costs eight bytes per block and supports up to 64 categories on one indexed field. A partial last block still needs one word. Additional storage includes copied row IDs and category codes. The immutable snapshot ties eligibility summaries to the indexed rows and categories.

The fixed-width word gives each category a bit position and lets the implementation use bitwise OR to build summaries and bitwise AND to test them during search. The experiments focus on pruning effectiveness and query performance with this encoding fixed. The protocol also reports array payloads and process peak RSS. [Summary implementation](../../src/04_pabp/pabp/categorical_blocks.py) · [Benchmark memory accounting](../05_comparison/BENCHMARK_PROTOCOL.md)

For $M$ blocks, the implemented summary array payload is $8M$ bytes. Modeled `uint8`, `uint16`, and `uint32` summaries would use $M$, $2M$, and $4M$ bytes and support up to 8, 16, and 32 categories, respectively. Two categories can fit in two bits per block, or $\lceil 2M/8\rceil$ bytes in one tightly packed array. These alternatives are storage estimates. The recorded timings use `uint64`. [Interactive memory comparison](learning/kmeans-ivf-pabp-lecture.html)

## When work savings matter

At 1% independent eligibility, a full 64-row block is empty with probability near $(1-0.01)^{64}\approx0.526$. A uniformly chosen exact-cardinality mask gives a finite-population correction. Vector-projection correlation can concentrate eligible rows across IVF lists, and the probe selection determines how many of those lists the query sees. Smaller blocks increase the expected chance of skipping each block while increasing the number of summary words and checks.

On the reference SIFT case at 250k rows with 1% random eligibility, PABP skips 53.5% of probed blocks and averages 8,710 row checks versus 18,563 for B3. Both achieve recall 0.882; PABP p50 is 0.182 ms versus 0.030 ms for B3. A saved membership check has a different cost from a block check, loop, gather or score. The reference experiment compares implementations and does not profile these terms separately. The short sweep includes lower-latency PABP cases at recall 0.15 or below. [Both recorded runs](../05_comparison/results/RECORDED_EXPERIMENTS.md) · [Proof and tests](../../tests/test_categorical_blocks.py)

## Dataset-specific experimental results

[SIFT](sift_128/B4_SIFT_128_RESULTS.md) · [GIST](gist_960/B4_GIST_960_RESULTS.md) · [Deep](deep_96/B4_DEEP_96_RESULTS.md) · [GloVe](glove_100/B4_GLOVE_100_RESULTS.md) · [Cohere Wikipedia](cohere_wikipedia/B4_COHERE_WIKIPEDIA_RESULTS.md)
