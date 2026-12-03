# PABP architecture and stage diagrams

Location `research/05_comparison/architecture/` · [Repository overview](../../../README.md) · [Source guide](../../../src/CODE_CATALOG.md) · [Research guide](../../RESEARCH_CATALOG.md)

The overview follows one dataset family at a time. The five sources span local and global image descriptors, learned image features, word embeddings and Wikipedia passage embeddings. Their precomputed vectors feed the same index and query design. [Dataset inventory](../DATASETS.md)

![Five vector families feed IVF construction. An OR gate summarizes each block, and an AND gate plus a zero test route queries to skip or inspect blocks. Ranked results feed the application and the benchmark.](figures/complete_system_architecture.svg)

[Open full-size architecture](figures/complete_system_architecture.svg) · [Implementation map](../../04_pabp/docs/ARCHITECTURE.md)

- **Index build.** FAISS trains IVF and assigns each base vector to a list. PABP keeps the list order and groups consecutive IDs. A bitwise OR of the row category bits yields each block's presence word. The summaries can be reused for every query against that snapshot.
- **Filtered query.** The query vector picks the nearest IVF lists. The allowed categories yield a second bit word. The AND gate tests their intersection. A zero result skips the block. A nonzero result triggers an exact category check for each row in that block before scoring and ranking.
- **Results and evaluation.** The application can add scores and external IDs. The benchmark evaluates B1–B4 against B0, which scores the full base to establish the exact filtered top-k. B1 scores only eligible rows and returns the same exact answer. B2, B3 and PABP share IVF.

The method diagrams expand each path at the boundaries that matter for its algorithm. Each stage names its inputs, operation and outputs. The logical gates depict bitwise operations performed in software.

| Figure | What it shows | Implementation and research |
| --- | --- | --- |
| [B1 · Exact pre-filter](figures/exact_prefilter_stages.svg) | Three stages from eligible positions through exhaustive scoring to the exact top-k. | [Code](../../../src/01_exact_prefilter/exact_prefilter/CODE_GUIDE.md) · [Study and lecture](../../01_exact_prefilter/STUDY.md) |
| [B2 · IVF post-filter](figures/ivf_postfilter_stages.svg) | Four stages for IVF routing, the bounded unfiltered pool, the late predicate and the filtered output. | [Code](../../../src/02_ivf_postfilter/ivf_postfilter/CODE_GUIDE.md) · [Study and lecture](../../02_ivf_postfilter/STUDY.md) |
| [B3 · FAISS bitmap](figures/faiss_bitmap_stages.svg) | Three stages for bitmap packing, the native filtered scan and the ranked output. | [Code](../../../src/03_faiss_bitmap/faiss_bitmap/CODE_GUIDE.md) · [Study and lecture](../../03_faiss_bitmap/STUDY.md) |
| [B4 · PABP](figures/pabp_stages.svg) | Four stages for reusable block words, query routing, block pruning and ranking of eligible survivors. | [Code](../../../src/04_pabp/pabp/CODE_GUIDE.md) · [Study, sources and lecture](../../04_pabp/STUDY.md) |

The SVGs are editable vector files. Run `python research/05_comparison/architecture/build_stage_diagrams.py` from the repository root to regenerate them from the method-specific stage definitions and the overview layout. The section styling takes inspiration from MedCLIPSeg++. The example strips illustrate the algorithms with synthetic inputs. [Diagram source](build_stage_diagrams.py) · [Acknowledgments](../../ACKNOWLEDGEMENTS.md#acknowledgments)
