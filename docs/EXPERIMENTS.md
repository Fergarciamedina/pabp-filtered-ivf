# Experimental protocol

## Research question

Under which combinations of filter selectivity, metadata distribution, and block size do conservative categorical summaries reduce filtered IVF search work enough to justify construction, memory, and query-time overhead?

## Search methods

All methods receive the same query vector, categorical equality predicate, and requested result count `k = 10`.

| ID | Method | Operation |
| --- | --- | --- |
| B1 | Exact pre-filter | Compute distances to every eligible vector and return the exact nearest `k`. This is the filtered ground truth. |
| B2 | IVF post-filter | Retrieve a fixed number of unfiltered candidates, then retain eligible IDs. |
| B3 | FAISS bitmap filter | Scan selected IVF lists with `IDSelectorBitmap` eligibility checks. |
| B4 | PABP | Check a categorical-presence summary for each block, skip impossible blocks, then check metadata and compute distances for eligible vectors in surviving blocks. |

PABP divides each IVF list into consecutive blocks of at most `block_size` vectors without changing centroid assignments. Summaries must be conservative: a block may be skipped only if no contained record can satisfy the predicate. B3 and B4 may return the same neighbors under equivalent IVF settings; PABP's proposed benefit is fewer individual eligibility checks or less traversal work, not a presumed recall gain.

## Stages and completion criteria

| Stage | Inputs | Required output and check |
| --- | --- | --- |
| 1. Data preparation | Downloaded vectors and queries | Typed vectors, stable IDs, dimensions, distance metric, source URL, subset rule, and checksum; no dataset files committed |
| 2. Metadata and ground truth | Prepared vectors and fixed seed | Saved labels for each selectivity and distribution; exact filtered top-10 IDs recomputed for each predicate |
| 3. Index construction | Prepared vectors and index parameters | Shared IVF assignments, FAISS index, PABP block summaries, build time, and measured memory usage |
| 4. Search evaluation | Identical queries, labels, and index settings | Per-query results and timings for B1–B4, including valid-result counts and search-work counters |
| 5. Analysis | Raw per-query records | Aggregate tables and figures with quality and cost reported together; explain observed trade-offs |

The final reproducibility entry point should run these stages in order from configuration files. It must record the resolved configuration, dependency versions, hardware, and random seed with every run. A small deterministic fixture should verify block-pruning correctness before large benchmark runs.

## Experimental variables

- Run profiles: `small`, `medium`, and `large` have per-family target counts in `configs/profiles.json`. These are requested subset sizes, not a claim that every source contains enough accessible vectors. A run must fail clearly when the requested count cannot be obtained; it must never silently substitute a smaller sample.
- Dataset families: SIFT-128, GIST-960, Deep-96, GloVe-100, and Cohere Wikipedia embeddings. Record the actual vector dimension, source version, subset size, and metric for each downloaded variant. Do not infer these from the family name.
- Predicate selectivity: 50%, 10%, 1%, and 0.1% of the indexed vectors, with actual eligible counts recorded.
- Metadata distribution: independent random labels and a documented vector-correlated assignment. The correlated construction must use only base-vector structure and must not inspect evaluation queries or ground-truth neighbors.
- IVF parameters: `nlist` and `nprobe`; use identical trained centroids and probed lists for comparable methods where technically possible.
- PABP parameter: `block_size`. Record the block-size grid before comparing performance.
- Fixed candidate budget for B2, query sample, random seed, number of timed repetitions, and thread count.

All methods within an experiment must use the same dataset subset, query vectors, predicate labels, ID mapping, and distance metric. Record any implementation difference that prevents a direct comparison.

## Measurements

| Metric | Definition |
| --- | --- |
| Filtered Recall@10 | Fraction of exact eligible top-10 IDs returned; report how queries with fewer than ten eligible vectors are handled. |
| Result completeness | Number of valid returned IDs divided by `min(k, eligible_count)`; report zero-eligible queries separately. |
| p50 and p95 latency | Median and 95th percentile of full filtered query time, including summary and eligibility checks. |
| QPS | Completed queries divided by measured search time for a specified execution mode. |
| IDs examined | Number of records considered for eligibility or candidate processing, with method-specific counting rules stated. |
| Blocks skipped | PABP blocks proven unable to satisfy the predicate, reported as count and fraction of visited blocks. |
| Build time and memory | IVF and PABP construction times, process peak RSS, and separately labeled Python block-structure estimates. Native FAISS memory and isolated PABP overhead still require more precise instrumentation. |

Save raw per-query measurements and return IDs before aggregation. Report recall and completeness alongside latency. For B3 and PABP, distinguish algorithmic work counters from wall-clock time because FAISS uses optimized native code while the prototype may run in Python.

## Reproducibility record

Every published result should identify the dataset source and checksum, subset selection, preprocessing, metadata assignment and seed, exact ground-truth procedure, dependency versions, host CPU and RAM, thread count, index parameters, candidate budget, block size, repetitions, and aggregation method. Results must come from measured runs; planned values and theoretical skip probabilities are not measurements.

## Data and execution plan

Raw vectors are needed to run an experiment, but the complete upstream collection is not required when an approved subset can be obtained and documented. Keep datasets in `project/data/`, outside the Git repository. Use `project/data/<dataset_id>/source/` for source files and `project/data/<dataset_id>/prepared/` for the selected float32 vectors and queries. Store a manifest with source URL and revision, source checksum, selection rule and seed, vector count, actual dimension, metric, normalization, and prepared-file checksums. Do not store dataset bytes or private tokens in Git.

Approximate float32 base-vector storage for the proposed profile counts is 0.90 GB (small), 4.69 GB (medium), and 10.53 GB (large) if Cohere vectors have 1024 dimensions. These totals exclude source files, queries, indexes, temporary copies, metadata, and result artifacts. They are capacity estimates, not measured experiment results. Prepare one family at a time; keep the subsets nested so smaller profiles reuse prefixes of the same prepared vector array rather than duplicating all vectors.

The five families should be prepared and tested one at a time. The medium and large profiles may run in a hosted environment if local storage or RAM is insufficient. The source format matters: an HDF5 or monolithic archive may require downloading the complete source file before extracting a subset. A profile size alone does not make a source download smaller. Use a source that supports streaming or shards when available, or prepare the subset in the hosted environment and retain only the small result bundle locally. Cohere's published Wikipedia dataset supports streaming; verify its actual embedding dimension rather than assuming 768 dimensions.

The benchmark runner accepts dataset and results roots through `PABP_DATA_DIR` and `PABP_RESULTS_DIR`, so the same code can run with local paths or mounted cloud storage. A Colab run can clone the code, install the pinned dependencies, mount storage for data and results, and invoke `scripts/run_benchmark.py` for one profile and dataset family at a time. Export `raw.csv`, `summary.csv`, `summary.md`, and `run.json` from each completed run. Save large vectors in mounted storage rather than the temporary Colab working directory. A dedicated Colab notebook and automated experiment grid remain to be implemented.

In Colab, mount Drive, place or clone this repository at `/content/drive/MyDrive/pabp-filtered-ivf`, and keep prepared arrays under `/content/drive/MyDrive/pabp-data/<dataset_id>/prepared/`. If the GitHub repository is private, use an authenticated clone or upload a code archive; do not place an access token in a notebook. Then run these cells:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%cd /content/drive/MyDrive/pabp-filtered-ivf
%pip install -r requirements.txt
%env PABP_DATA_DIR=/content/drive/MyDrive/pabp-data
%env PABP_RESULTS_DIR=/content/drive/MyDrive/pabp-results
!python scripts/run_benchmark.py --profile large --dataset sift_128 --metric l2 --queries 20
```

Check available RAM before choosing a profile. A large profile may exceed a particular Colab runtime even when its prepared vector file fits on Drive; FAISS also holds an index in memory and the runner computes exact filtered ground truth. Keep `run.json` and the three result tables, which are small enough to review independently of the data. A controlled comparison must use matching profile, queries, metadata seed, and parameters across methods and hosts; latency from different hardware should not be pooled.

The raw CSV consumed by `scripts/summarize.py` requires the following columns: `profile`, `dataset`, `vector_count`, `method`, `distribution`, `selectivity`, `nlist`, `nprobe`, `block_size`, `candidate_budget`, `run_id`, `recall_at_10`, `completeness`, `latency_ms`, `ids_examined`, and `blocks_skipped`. Use an empty string for a parameter that does not apply to a method. Each row represents one timed query. Additional columns may record query ID, returned IDs, eligible count, build time, and memory. The summarizer reports sequential QPS from the sum of per-query latencies; it does not claim concurrent throughput.

The current runner rejects a scenario with fewer than ten eligible vectors, rather than assigning a misleading Recall@10 value to an empty or undersized ground-truth set. Its intended selectivity grid and profile sizes leave at least 50 eligible vectors. Record rejected scenarios and their eligible counts separately if a future grid explores smaller samples or more restrictive predicates.
