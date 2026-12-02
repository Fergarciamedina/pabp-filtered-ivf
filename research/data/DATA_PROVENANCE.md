# Dataset provenance and handling

This folder documents and caches the original inputs used by the benchmark. It is not the location for indexes, prepared vectors, synthetic labels, or experiment results. The runner's default cache is `research/data/sources/`; it is ignored by Git. Large source data should remain outside the repository. The project workspace may keep the same sources under `project/data/input/raw_dataset/<dataset_id>/source/` instead; pass that parent directory with `--data-dir`.

## Five source families

| Dataset | What the source contains | Published source and acquisition |
|---|---|---|
| SIFT (`sift_128`) | 128-dimensional local image descriptors, with ANN-Benchmarks `train` and `test` arrays. | TEXMEX SIFT, distributed as an [ANN-Benchmarks HDF5 file](https://ann-benchmarks.com/sift-128-euclidean.hdf5). |
| GIST (`gist_960`) | 960-dimensional global image descriptors, with `train` and `test` arrays. | TEXMEX GIST, distributed as [ANN-Benchmarks HDF5](https://ann-benchmarks.com/gist-960-euclidean.hdf5). |
| Deep (`deep_96`) | 96-dimensional learned image features from the Deep1B/Deep10M sample, with `train` and `test` arrays. | Distributed as [ANN-Benchmarks HDF5](https://ann-benchmarks.com/deep-image-96-angular.hdf5). |
| GloVe (`glove_100`) | 100-dimensional Twitter word embeddings, with `train` and `test` arrays; ANN-Benchmarks keeps vector coordinates and not token strings. | Based on Stanford GloVe Twitter 27B and distributed as [ANN-Benchmarks HDF5](https://ann-benchmarks.com/glove-100-angular.hdf5). |
| Cohere Wikipedia (`cohere_wikipedia`) | 1,024-dimensional embeddings for Simple English Wikipedia passages in Parquet records, with `_id`, title, text, URL and `emb` fields. | [CohereLabs dataset](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3), `simple` configuration pinned to commit `ade45fb52bd549f5e8c065636fe4160a43c2af36`. |

The [dataset inventory](../05_comparison/DATASETS.md) records shapes, distance metrics, source splits, file sizes and checksums. Attribution to dataset creators and distributors is in [ACKNOWLEDGEMENTS.md](../ACKNOWLEDGEMENTS.md). The source datasets are read as inputs; the project does not write generated category labels back into these files.

## Download and local layout

From the repository root, the benchmark runner's `--download` option acquires any missing files needed for the selected run and retains them under the source cache. Without that option, it reads sources already present in the selected data directory. The default source directory can be changed with `--data-dir` or `PABP_DATA_DIR`. Example:

```bash
python research/05_comparison/run_scalability.py \
  --stage run --download --dataset sift_128 \
  --config research/05_comparison/configs/scalability_100q.json \
  --run-id sift_source_check
```

Expected layout:

```text
<data-dir>/
├── sift_128/source/sift-128-euclidean.hdf5
├── gist_960/source/gist-960-euclidean.hdf5
├── deep_96/source/deep-image-96-angular.hdf5
├── glove_100/source/glove-100-angular.hdf5
└── cohere_wikipedia/source/<pinned simple Parquet shards>
```

For Cohere, acquisition uses the required shards in the pinned `simple` configuration: base rows are selected in order from shards `0000` through `0005`, while held-out queries are selected from shard `0006`. The runner downloads only the shards needed for the requested base size and query selection. Source verification details and exact checksums are recorded with the benchmark inventory and each campaign manifest.

## From raw sources to experiment inputs

The raw HDF5 or Parquet file provides the vector rows and the source-defined train/test or shard boundaries. For the HDF5 families, the benchmark takes a prefix of `train` as the indexed base and draws held-out queries from `test`. For Cohere, it takes the base prefix from shards `0000`–`0005` and held-out queries from `0006`. Increasing `N` uses nested prefixes of the same ordered base rows. This preserves dataset identity and row order while the indexed count changes.

The controlled filter labels are synthetic experiment inputs. The benchmark derives seeded random or vector-correlated eligibility masks at the requested selectivities, stores them alongside each campaign, and supplies the same predicate to B1, B2, B3 and PABP. These masks are not native SIFT/GIST/Deep/GloVe labels and are not Cohere's `_id`, title, text or URL fields. Historical masks in `project/data/process/` are generated caches, not source metadata. The [shared protocol](../05_comparison/BENCHMARK_PROTOCOL.md) explains the generation and evaluation steps.

This document ends at dataset selection and experiment input provenance. Method-specific array preparation, index construction, PABP summaries, and search behavior are explained in each numbered method's [study and code guide](../RESEARCH_CATALOG.md). Shared metrics and figures are documented under [05_comparison](../05_comparison/).
