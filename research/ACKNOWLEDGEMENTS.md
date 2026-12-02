# Attribution and research sources

This record credits the algorithms, datasets, software, and prior work used in the study.

## Acknowledgments

The project acknowledges the FAISS developers, the ANN-Benchmarks maintainers, the creators of the original SIFT, GIST, Deep, and GloVe vectors, and CohereLabs for publishing the Wikipedia embeddings. Their software and datasets make the controlled comparison possible. The vector database project defines the filtered ANN problem and motivates the controlled evaluation. The documentation and stage diagrams use the organization of the companion [MedCLIPSeg++ project](https://github.com/Fergarciamedina/MedCLIPSeg-plus-plus) as a design reference. Specific scientific and software contributions follow below.

The interactive learning material was informed by the professor's lectures on vector representations, exact and approximate search, k-means clustering and IVF. The examples and browser simulations in the lecture are synthetic teaching material created for this project.

## Methods and related work

| Component or idea | Source and credit | Use in this project |
| --- | --- | --- |
| IVF indexing and vector search primitives | [FAISS project and library paper](https://arxiv.org/abs/2401.08281); [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) | `IndexIVFFlat`, centroid selection, and native vector search from the FAISS library. |
| B1, exact pre-filtering | Standard exhaustive filtered nearest-neighbor procedure discussed in [Li et al., *Attribute Filtering in Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2508.16263) | Python implementation of exact filtered ground truth. |
| B2, IVF post-filtering | Standard search-then-filter strategy described in [Li et al.](https://arxiv.org/abs/2508.16263) | Project code calls FAISS for a fixed candidate budget, then checks the eligibility mask. |
| B3, bitmap filtering | [FAISS `IDSelectorBitmap` documentation](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query) | Project code supplies the eligibility bitmap to FAISS. Individual-ID filtering is existing FAISS functionality. |
| B4, PABP | Project implementation of conservative categorical-presence summaries within FAISS IVF lists | The controlled evaluation of fixed-size blocks, metadata layout, work avoided, and overhead is the project contribution. Block skipping is an established technique. |
| Earlier block-summary research | Bruch et al., [*Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations* (SEISMIC)](https://arxiv.org/abs/2404.18812) | Related work using block summaries in learned sparse retrieval. |
| Earlier filtered ANN research | [IVF++ paper, DOI 10.1109/BigData66926.2025.11402093](https://ws-d2et.w.waseda.jp/?page_id=128); [pg_turbovec filtering documentation](https://pgxn.org/dist/pg_turbovec/2.14.0/docs/FILTERING.html); [Li et al.](https://arxiv.org/abs/2508.16263) | Related approaches and evidence that attribute-aware IVF and block skipping already exist. PABP implements categorical bitsets over dense IVF lists. |

The project's synthetic eligibility masks, random and vector-correlated assignment rules, benchmark wrapper, and CSV summaries are implemented in this repository. Their definitions are documented in [BENCHMARK_PROTOCOL.md](05_comparison/BENCHMARK_PROTOCOL.md). The implementation uses FAISS and NumPy operations.

The selectivity sweep uses Li et al. for problem context. The authors published a [corrigendum](https://doi.org/10.1145/3803528). The timing protocol follows the practice of documenting the execution environment, sampling and aggregation. [Hoefler and Belli](https://doi.org/10.1145/2807591.2807644)

The method studies give their own citations and explain the connection to this implementation. [B1](01_exact_prefilter/STUDY.md) · [B2](02_ivf_postfilter/STUDY.md) · [B3](03_faiss_bitmap/STUDY.md) · [B4 and origin of the block-pruning idea](04_pabp/STUDY.md).

## Dataset provenance

| Project ID | Data creator and distribution | Provenance note |
| --- | --- | --- |
| `sift_128` | [TEXMEX SIFT corpus](http://corpus-texmex.irisa.fr/), redistributed as [ANN-Benchmarks HDF5](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets) | Local image feature descriptors with train and test arrays. |
| `gist_960` | [TEXMEX GIST corpus](http://corpus-texmex.irisa.fr/), redistributed as [ANN-Benchmarks HDF5](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets) | Global image descriptors with train and test arrays. |
| `deep_96` | Deep image descriptors identified as DEEP1B/Deep10M by [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets); [dataset construction code](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | The benchmark HDF5 contains 9,990,000 training vectors. |
| `glove_100` | [GloVe project](https://github.com/stanfordnlp/GloVe) by Pennington, Socher, and Manning; [ANN-Benchmarks construction code](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | The ANN-Benchmarks 100-dimensional file is constructed from **GloVe Twitter 27B** vectors. The HDF5 has 1,183,514 training vectors. Cite the [GloVe paper](https://aclanthology.org/D14-1162/) when describing the embeddings. |
| `cohere_wikipedia` | [CohereLabs Wikipedia 2023-11 multilingual embedding dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3), which credits the Wikipedia source and Cohere Embed V3 | The experiments use deterministic prefixes of the pinned `simple` configuration and reserve queries from its final shard. Preparation verifies `_id` values and converts `emb` to normalized float32. The corpus source is pinned by commit in the [dataset inventory](05_comparison/DATASETS.md). |

ANN-Benchmarks provides the four HDF5 benchmark files and their train/test split. The study recomputes exact filtered neighbors using generated eligibility labels. Exact source file sizes, shapes, and SHA-256 checksums are recorded in [DATASETS.md](05_comparison/DATASETS.md). See [dataset provenance](data/DATA_PROVENANCE.md) for acquisition and partitioning details.

Consult each source for its dataset terms.

## Software and assistance

The principal libraries are [NumPy](https://numpy.org/), [FAISS](https://github.com/facebookresearch/faiss), [h5py](https://www.h5py.org/), and [Apache Arrow / PyArrow](https://arrow.apache.org/docs/python/). Source acquisition uses [curl](https://curl.se/) and the Colab cell uses [Astral uv](https://docs.astral.sh/uv/guides/scripts/) for Python and dependency setup. Version pins are in [the research requirements](05_comparison/requirements.txt). The benchmark relies on these libraries for indexing, array processing, data loading and installation.

OpenAI Codex assisted with code, documentation, and implementation review. The project author remains responsible for verifying code behavior, source attribution, experimental results, and conclusions.
