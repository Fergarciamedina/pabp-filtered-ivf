# Search blocks and their contracts

Each search block receives one query and returns ranked row IDs with available work counters. The experiment runner handles batches, repetitions, latency and recall outside the block. Data preparation aligns the base vectors and metadata by row position.

| Block | Inputs | Outputs | Implementation |
| --- | --- | --- | --- |
| B1 · Exact pre-filter | Base vectors, query, eligible row IDs, metric and `k` | Up to `k` exact eligible IDs. `ids_examined` is the eligible count. These IDs give the ground truth for B2–B4. | [exact_prefilter.py](../../src/01_exact_prefilter/exact_prefilter/__init__.py) |
| B2 · IVF post-filter | Shared IVF, query, Boolean eligibility mask, `nprobe`, candidate budget and `k` | Up to `k` eligible IDs from the unfiltered candidate set. The work counter counts returned candidates checked against the mask. | [ivf_postfilter.py](../../src/02_ivf_postfilter/ivf_postfilter/__init__.py) |
| B3 · FAISS bitmap | Shared IVF, query, bitmap selector, `nprobe` and `k`. The benchmark keeps the bitmap bytes alive while FAISS uses the selector. | Up to `k` eligible IDs from the probed lists. The runner estimates IDs examined from the lengths of those lists. | [faiss_bitmap.py](../../src/03_faiss_bitmap/faiss_bitmap/__init__.py) |
| B4 · PABP | Shared IVF, base vectors, query, category codes, precomputed block summaries, allowed-category bits, metric, `nprobe` and `k` | Up to `k` eligible IDs from surviving blocks, plus the number of IDs examined and blocks skipped. | [categorical_blocks.py](../../src/04_pabp/pabp/categorical_blocks.py) |

| Preparation block | Inputs | Outputs |
| --- | --- | --- |
| Shared IVF | Base vectors, metric, seeded training sample and `nlist` | One IVF index and the row IDs in each inverted list |
| Predicate preparation | Category labels and allowed values, or the seeded workload generator | Identical eligible rows expressed as IDs for B1, a mask for B2, a bitmap for B3 and allowed-category bits for B4 |
| PABP summaries | IVF row IDs, category codes and block size | One reusable category bitset per block |

The public `PABPIndex` accepts the original category values and takes care of the B4 preparation blocks. Its query results include scores and any original IDs supplied by the caller. [Public input guide](../04_pabp/docs/API_AND_USAGE.md) · [Mathematical definitions](METRICS_AND_FORMULAS.md)
