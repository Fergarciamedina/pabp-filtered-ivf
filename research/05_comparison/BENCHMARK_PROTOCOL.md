# Experimental protocol

Under which combinations of filter selectivity, metadata distribution, indexed vector count, block size, and IVF search depth does PABP reduce enough search work to justify its construction, storage, and query overhead?

[Source and method attribution](../ACKNOWLEDGEMENTS.md) · [Experimental and hardware rationale](EXPERIMENTAL_RATIONALE.md)

## Workflow

```mermaid
flowchart LR
    DATA["Source vectors"] --> PREFIX["First N rows"]
    PREFIX --> INDEX["Shared IVF index"]
    PREFIX --> META["Seeded eligibility masks"]
    PREFIX --> METHODS["B1, B2, B3, B4"]
    META --> METHODS
    INDEX --> METHODS
    QUERY["Held-out queries"] --> METHODS
    METHODS --> RESULTS["Recall + latency + work"]
    RESULTS --> ANALYSIS["Tables and figures"]
```

## Methods

All four methods use the same indexed vectors, queries, eligible IDs, distance metric, and requested result count `k = 10`. IVF methods share the same trained index and use the same `nprobe` within a scenario.

| ID | Method | Operation |
| --- | --- | --- |
| B1 | Exact pre-filter | Score every eligible vector and return the exact filtered top 10. |
| B2 | IVF post-filter | Request a fixed budget of unfiltered FAISS candidates, then retain eligible IDs. |
| B3 | FAISS bitmap filter | Apply `IDSelectorBitmap` while scanning the probed lists. |
| B4 | PABP | Test each block’s categorical bitset, skip incompatible blocks, and check IDs in surviving blocks. |

PABP preserves the FAISS list assignments and order. It builds a categorical presence bitset for each block and reuses it for predicates on the same indexed metadata column. When B3 and B4 visit the same lists, the conservative summary preserves the eligible candidate set. The returned top 10 can differ at ties or because FAISS and NumPy compute scores with different floating-point arithmetic. The runner records the proportion of identical B3/B4 ID sets and checks that returned IDs are unique, in bounds, and eligible. See [attribution and related work](../ACKNOWLEDGEMENTS.md).

## Shared inputs and method-specific parameters

| Parameter | Where it applies | Why it varies or stays fixed |
| --- | --- | --- |
| Family and indexed count `N` | All four methods | Compare the same prefix within a case and study how work changes with index size. |
| Query set, metric, eligible rows and `k=10` | All four methods | Measure every method against the same filtered target from B1. |
| IVF lists and `nprobe` | B2, B3 and B4 | Share one IVF index and probe the same number of lists within a case. B1 searches the eligible rows exactly. |
| Candidate budget | B2 | Limits the unfiltered candidates available before post-filtering. Sweeping it shows the cost of recovering more eligible results. |
| Block size | B4 | Controls the number of block tests and how many IDs can be skipped together. |
| Selectivity and metadata distribution | All four methods | Hold the eligible count fixed while testing how the spatial placement of eligible rows affects pruning. |

The runner records shared and method-specific settings in each case manifest. A B2 budget change affects only B2's search. A PABP block-size change affects only B4's search. Intermediate work differs by design, so compare recall, completeness and latency under the same scenario and state exactly what each work counter counts. [Block inputs and outputs](METHOD_CONTRACTS.md)

## Query inputs and selection

A query is a real, precomputed source embedding. Indexed vectors and queries come from different source partitions. For a given family, the runner fixes its query prefix across indexed counts, filters, methods and repetitions.

| Family | Indexed rows | Queries used in the local validation |
| --- | --- | --- |
| SIFT | First `N` rows of HDF5 `train` | HDF5 `test[0:4]` |
| GIST | First `N` rows of HDF5 `train` | HDF5 `test[0:4]` |
| Deep | First `N` rows of HDF5 `train` | HDF5 `test[0:4]` |
| GloVe | First `N` rows of HDF5 `train` | HDF5 `test[0:4]` |
| Cohere Wikipedia | First `N` embeddings from shards `0000`–`0005`, in source order | Rows 0–3 of the `emb` column in shard `0006` |

The HDF5 test split holds out the queries from the index. For Cohere, a separate shard plays the same role. Its local query source IDs, in order, are `20231101.simple_944668_0`, `20231101.simple_944668_1`, `20231101.simple_944668_2` and `20231101.simple_944670_0`. Query IDs in the measurement CSV are zero-based positions in the selected query file. Its SHA-256 identifies the exact prepared float32 matrix. [Source inventory](DATASETS.md) · [Archived manifests](results/RECORDED_EXPERIMENTS.md)

The local validation used four distinct queries per family so it could cover the entire 560-case parameter sweep with a short query run. Per method and scenario, it warmed up with query 0 and then timed all four queries twice. That gives eight timed calls and four distinct query vectors in each case, with 20 distinct query inputs across the five families. The 100-query reference run and full protocol select the first 100 rows from the same held-out sources, warms up with the first five and times the 100 queries three times per method and scenario. A larger query set gives more evidence about the distribution of latency and recall. [Local configuration](configs/scalability_validation.json) · [100-query reference configuration](configs/scalability_100q.json) · [Full configuration](configs/scalability.json)

## Scaling protocol

| Variable | Full protocol |
| --- | --- |
| Indexed count `N` | 100k, 250k, 500k, 1M. Cohere caps at 600k. |
| Held-out queries | Same 100 source query rows at every `N` within each family. Five warm-up queries and three timed repetitions. |
| Filter selectivity | 50%, 10%, 1%, 0.1% for random and vector-correlated metadata. |
| IVF | 128 lists, rebuilt for each `N` with the same seed and training rule. Sweep `nprobe` over 4, 8, and 16. |
| PABP | Block size 32, 64, or 128. |
| B2 | Candidate budget 100, 1,000, or 10,000. |
| Distance | Squared L2 for SIFT and GIST. Inner product on unit-normalized vectors for Deep, GloVe, and Cohere. |

The reference scenario uses `nprobe=8`, `block_size=64`, and `candidate_budget=100`. The anchored sweep changes one parameter at a time. It includes the reference once per predicate, for 56 scenarios per family and indexed count. B2–B4 order rotates across queries and repetitions. FAISS and the common BLAS thread controls use one thread in the scaling runner.

## Why two metadata distributions

Selectivity is the fraction of the indexed rows eligible for a filter. For example, a 1% filter makes 1,000 rows eligible at `N=100,000`. The seed is 42. Within each distribution, the experiments rank the rows and choose the first `round(N × selectivity)` rows.

- **Random.** A row's score is generated from its position and the seed without using its embedding. This tests eligibility that can be scattered across IVF lists and blocks.
- **Correlated.** A row's score is its projection onto a seeded direction in embedding space. The eligible rows come from one end of that projection, so their placement can align with IVF clusters. This tests whether grouping eligible rows leaves more blocks that can be skipped.

Both distributions use the same eligible count at a given selectivity. Comparing them isolates differences in where eligible rows fall under the two generated workloads. Each distribution has its own synthetic categorical column derived from one ranking. With ascending selectivities `[0.1%, 1%, 10%, 50%]`, bit 0 means eligible at 0.1% and bit 3 means eligible at 50%. The masks are nested, so each row has one of these codes.

| Category code | Filter memberships |
| --- | --- |
| 0 | Outside the top 50% |
| 8 | 50% |
| 12 | 10%, 50% |
| 14 | 1%, 10%, 50% |
| 15 | 0.1%, 1%, 10%, 50% |

For example, the 1% predicate allows codes 14 and 15. This encoding gives B1–B4 the same eligible set and lets PABP reuse its per-block summaries across the four filters. These codes represent workload membership. The public API uses the category field supplied by the caller. [Predicate formulas](METRICS_AND_FORMULAS.md#experimental-predicates)

Use [scalability.json](configs/scalability.json) for the full protocol or pass `--sizes` to change the indexed counts. The plan records the resolved settings, workload sizes, scenarios, and code hash.

See the [measured parameter coverage](results/RECORDED_EXPERIMENTS.md) for the values actually tested. The [algorithm and measurement formulas](METRICS_AND_FORMULAS.md) give the precise calculations.

## Ground truth and timing

B1 recomputes exact filtered neighbors for each dataset, size, and predicate. Its returned IDs and timing samples are reused across the search parameter settings that share that workload and predicate. The raw CSV associates each sample with its query and repetition. When comparing scenarios, treat matching B1 rows as repeated references to the same observations. A resumed suite may recompute B1 samples or build timings for remaining scenarios.

B3 and B4 latency includes their search work. The extra centroid lookup used to count the probed search space runs after timing. Build times are measured separately from query timings. The timed calls operate on an existing predicate mask, bitmap, or block summary. Their construction costs are recorded separately. Categorical query latency includes the predicate lookup, centroid probing, bitset intersections, ID eligibility checks, scoring, and ranking. Deriving benchmark category IDs from masks is recorded as `category_metadata_seconds`. The `pabp_build_seconds` measurement covers the bitset build, reused for all selectivities at the same distribution and block size.

| Metric | Definition |
| --- | --- |
| Filtered Recall@10 | Returned IDs that occur in B1's exact results, divided by `min(10, eligible_count)`. |
| Completeness | Number of valid returned IDs divided by the same denominator. Empty predicates are trivially satisfied and recorded with recall and completeness of 1. Exclude them when interpreting retrieval quality. |
| p50 and p95 latency | Percentiles of timed calls in milliseconds, including all recorded repetitions. |
| Sequential QPS | Timed calls divided by summed search latency. |
| IDs examined | B1 uses eligible vector count. B2 reports returned candidates tested against the predicate. B3 estimates membership checks from the lengths of the probed lists. B4 reports individual records examined in surviving blocks. B2's count excludes IVF scan work. |
| Block skip fraction | B4 skipped blocks divided by visited blocks across all timed calls. |
| Build time | FAISS index, list ID extraction, bitmap setup, and PABP summary construction are reported separately. |
| Memory | Process peak RSS is cumulative within a runner invocation. The runner records serialized FAISS bytes via a counting writer, bitmap payload bytes, category and summary array payload bytes, copied list ID bytes, and an estimate of Python wrapper overhead. Shared builds and storage figures can appear in multiple scenario rows and must be counted once per shared build. These figures do not isolate incremental native memory. |

In the paired comparison CSV, `p50_speedup_b3_over_b4` above 1 means lower B4 median latency. Interpret ratios alongside recall, completeness, checks avoided, and skipped blocks. A B2 budget change affects B2. A block-size change affects B4. The other methods are recorded with those scenarios for comparison.

## Data preparation and run evidence

See the [dataset inventory](DATASETS.md) and [measurement coverage](results/RECORDED_EXPERIMENTS.md).

ANN-Benchmarks source queries are selected from the `test` split. Cohere uses a fixed query prefix of shard 0006 and a base prefix from the preceding shards. This keeps queries disjoint from the index and fixed as the base grows. Source IDs, array checksums, dimensions, and metrics are recorded in the prepared manifest. Cohere vectors and queries are precomputed source embeddings.

A scenario directory appears once its raw CSV, summaries, and run manifest have been written. Resume with the saved suite name, code, settings, and inputs. CPU and session are recorded per scenario. Use separate run IDs for different machines and report latency by host. To analyze a partial run, use the export stage and retain the completion count in `analysis.md`.
