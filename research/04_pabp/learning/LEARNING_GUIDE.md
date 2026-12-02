# PABP Interactive Lecture Guide

[Open the lecture](kmeans-ivf-pabp-lecture.html) · [PABP study](../STUDY.md) · [Repository overview](../../../README.md)

Open the HTML in a browser with JavaScript enabled. The simulator works offline with sixteen synthetic vectors. Follow **Vectors → Queries → K-means → IVF → FAISS → Filters**. In Filters, select a method and compare all four on the same query and filter.

| Method | What to try |
| --- | --- |
| [B1 · Exact pre-filter](kmeans-ivf-pabp-lecture.html#b1) | Change the allowed collections. Compare the eligible IDs with the returned top-k. |
| [B2 · IVF post-filter](kmeans-ivf-pabp-lecture.html#b2) | Lower the shortlist budget and inspect which eligible IDs are missed. |
| [B3 · FAISS bitmap](kmeans-ivf-pabp-lecture.html#b3) | Pick a vector ID to see how integer division and remainder locate its bit. |
| [B4 · PABP](kmeans-ivf-pabp-lecture.html#pabp) | Change B or nlist in **Index construction**. Select a block to see how its row category bits are combined with OR. Switch to **Query time** to see how AND identifies blocks to skip. |

In **IVF**, change `nprobe` to see how closed lists affect recall. In **Vectors**, use the default 2D data, set q to (21, 17) and k to 2 to see IDs 4 and 12 tie. Raise k to 3 to return both.

In **PABP**, **Build work and memory** shows category reads, summary writes and storage as B or nlist varies. **Query time** shows pruning and compares the current `uint64` summary payload with the FAISS bitmap and narrower modeled formats. **Compare all four methods** shows recall, modeled work and estimated memory. The SIFT latency figure uses recorded measurements. [Four-method results and plots](../../05_comparison/results/RECORDED_EXPERIMENTS.md)

The teaching text and simulations were developed with generative AI assistance. The walkthrough design was informed by the MedCLIPSeg++ lesson. [Design reference](https://github.com/Fergarciamedina/MedCLIPSeg-plus-plus/blob/main/docs/learning/LEARNING_GUIDE.md) · [Project sources](../../ACKNOWLEDGEMENTS.md)
