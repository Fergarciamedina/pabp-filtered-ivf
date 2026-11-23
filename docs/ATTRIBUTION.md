# Attribution and research sources

This record identifies external algorithms, datasets, software, and related work used or discussed by the project. It is a provenance record for the repository; the final report must also cite the relevant papers and dataset creators next to the claims they support. Acknowledgment does not imply that an external author endorsed this project.

## Acknowledgments

The project acknowledges the FAISS developers, the ANN-Benchmarks maintainers, the creators of the original SIFT, GIST, Deep, and GloVe vectors, and CohereLabs for publishing the Wikipedia embeddings. Their software and datasets make the controlled comparison possible. Specific roles and sources follow below.

## Methods and related work

| Component or idea | Source and credit | Use in this project |
| --- | --- | --- |
| IVF indexing and vector search primitives | [FAISS project and library paper](https://arxiv.org/abs/2401.08281); [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) | `IndexIVFFlat`, centroid selection, and native vector search. FAISS is third-party software, not a project contribution. |
| B1, exact pre-filtering | Standard exhaustive filtered nearest-neighbor procedure; filtering context in [Li et al., *Attribute Filtering in Approximate Nearest Neighbor Search*](https://arxiv.org/abs/2508.16263) | Project Python implementation and filtered ground truth. The strategy is not claimed as novel. |
| B2, IVF post-filtering | Standard search-then-filter strategy described in [Li et al.](https://arxiv.org/abs/2508.16263) | Project code calls FAISS for a fixed candidate budget, then checks the eligibility mask. |
| B3, bitmap filtering | [FAISS `IDSelectorBitmap` documentation](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query) | Project code supplies the eligibility bitmap to FAISS. Individual-ID filtering is existing FAISS functionality. |
| B4, PABP | Project implementation of conservative categorical-presence summaries within FAISS IVF lists | The controlled evaluation of fixed-size blocks, metadata layout, work avoided, and overhead is the project contribution. Generic block skipping is not claimed as invented here. |
| Earlier block-summary research | Bruch et al., [*Efficient Inverted Indexes for Approximate Retrieval over Learned Sparse Representations* (SEISMIC)](https://arxiv.org/abs/2404.18812) | Related work using block summaries in learned sparse retrieval; its data structure and scoring problem differ from this dense IVF study. |
| Earlier filtered ANN research | [IVF++ paper](https://ieeexplore.ieee.org/document/11402093/); [pg_turbovec filtering documentation](https://www.pgxn.org/dist/pg_turbovec/2.14.0/docs/FILTERING.html); [Li et al.](https://arxiv.org/abs/2508.16263) | Related approaches and evidence that attribute-aware IVF and block skipping already exist. None of their implementations is copied into PABP. |

The project's synthetic eligibility masks, random and vector-correlated assignment rules, benchmark wrapper, and CSV summaries are implemented in this repository. Their definitions are documented in [EXPERIMENTS.md](EXPERIMENTS.md). The implementation uses FAISS and common NumPy operations; it does not import SEISMIC, IVF++, or pg_turbovec code. The final report should cite the above work when discussing novelty and comparisons.

## Dataset provenance

| Project ID | Data creator and distribution | Provenance note |
| --- | --- | --- |
| `sift_128` | [TEXMEX SIFT corpus](http://corpus-texmex.irisa.fr/), redistributed as [ANN-Benchmarks HDF5](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets) | Image local-feature descriptors; the downloaded HDF5 provides train and test arrays. |
| `gist_960` | [TEXMEX GIST corpus](http://corpus-texmex.irisa.fr/), redistributed as [ANN-Benchmarks HDF5](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets) | Image descriptors; the downloaded HDF5 provides train and test arrays. |
| `deep_96` | Deep image descriptors identified as DEEP1B/Deep10M by [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks/blob/main/README.md#data-sets); [dataset construction code](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | The local HDF5 has 9,990,000 training vectors. `deep_96` is a project dataset ID, not a claim that the full Deep1B collection was downloaded. |
| `glove_100` | [GloVe project](https://nlp.stanford.edu/projects/glove/) by Pennington, Socher, and Manning; [ANN-Benchmarks construction code](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/datasets.py) | The ANN-Benchmarks 100-dimensional file is constructed from **GloVe Twitter 27B** vectors, not the 400,000-word Wikipedia/Gigaword release. The HDF5 has 1,183,514 training vectors. Cite the [GloVe paper](https://nlp.stanford.edu/pubs/glove.pdf) when describing the embeddings. |
| `cohere_wikipedia` | [CohereLabs Wikipedia 2023-11 multilingual embedding dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3), which credits the Wikipedia source and Cohere Embed V3 | The experiments use deterministic prefixes of the pinned `simple` configuration and reserve queries from its final shard. `_id` is preserved and `emb` is converted to normalized float32. The full collection was not downloaded. |

ANN-Benchmarks provides the four HDF5 benchmark files and their train/test split. Its published unfiltered neighbors are not valid ground truth for this project's synthetic predicates; exact filtered neighbors must be recomputed for each condition. The eligibility labels are project-generated and are not native attributes of these datasets. Exact local file sizes, shapes, and SHA-256 checksums are recorded in [DATA_STATUS.md](DATA_STATUS.md).

Source acknowledgments do not establish a common license for every underlying dataset. The repository keeps all dataset bytes outside Git. Any later redistribution should be checked against the terms of the specific source.

## Software and assistance

The principal libraries are [NumPy](https://numpy.org/), [FAISS](https://github.com/facebookresearch/faiss), [h5py](https://www.h5py.org/), and [Apache Arrow / PyArrow](https://arrow.apache.org/docs/python/). Source acquisition uses [curl](https://curl.se/) and the Colab cell uses [Astral uv](https://docs.astral.sh/uv/guides/scripts/) for Python and dependency setup. Version pins are in `requirements.txt`. Their authors retain credit for these libraries; the repository contains calls to them, not copies of their implementations.

OpenAI Codex assisted with repository organization, preparation scripts, documentation, and implementation review. The project author remains responsible for verifying code behavior, source attribution, experimental results, and conclusions.
