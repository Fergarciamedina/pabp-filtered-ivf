# Experimental protocol

Under which combinations of filter selectivity, metadata distribution, block size, and IVF search depth does PABP reduce enough search work to justify its construction, storage, and query overhead?

## Workflow

```mermaid
flowchart LR
    DATA["Real dataset vectors"] --> INDEX["Shared IVF index"]
    META["Seeded eligibility masks"] --> METHODS["B1, B2, B3, B4"]
    INDEX --> METHODS
    QUERY["Held-out queries"] --> METHODS
    METHODS --> RESULTS["Recall + latency + work"]
    RESULTS --> ANALYSIS["Tables and figures"]
```

## Methods

All four methods use the same indexed vectors, queries, Boolean predicate mask, distance metric, and requested result count `k = 10`. IVF methods share the same trained index and use the same `nprobe` within a scenario.

| ID | Method | Operation |
| --- | --- | --- |
| B1 | Exact pre-filter | Score every eligible vector and return the exact filtered top 10. |
| B2 | IVF post-filter | Request a fixed budget of unfiltered FAISS candidates, then retain eligible IDs. |
| B3 | FAISS bitmap filter | Apply `IDSelectorBitmap` while scanning the probed lists. |
| B4 | PABP | Test categorical presence or an active-mask summary per block, skip impossible blocks, and check IDs in surviving blocks. |

PABP keeps the original FAISS IVF assignments and list order. The historical `mask` version uses one Boolean per block for the active predicate. The `categorical` version builds a 64-bit category presence summary per block and reuses it across predicates for the indexed category column. [System design](SYSTEM_DESIGN.md) When B3 and B4 visit the same lists, the conservative summary preserves the eligible candidate set. The returned top 10 can differ at ties or because FAISS and NumPy compute scores with different floating-point arithmetic. The runner records the proportion of identical B3/B4 ID sets and checks that returned IDs are unique, in bounds, and eligible. See [attribution and related work](ATTRIBUTION.md).

## Configured experiment

- Dataset sizes come from [profiles.json](../configs/profiles.json). SIFT and GIST use squared L2 distance. Deep, GloVe, and Cohere use inner product on unit-normalized vectors.
- The seed is 42. Independent random masks sample exactly the rounded eligible count without replacement. Correlated masks select a prefix ranked by projection onto a seeded direction in vector space. The masks depend on base vectors and the seed. For the categorical comparison, joint mask membership becomes one category per vector, preserving the eligible IDs in every original predicate.
- The benchmark evaluates 50%, 10%, 1%, and 0.1% selectivity for each distribution. It records the actual eligible count.
- The default `nlist` is 128. The suite sweeps `nprobe` over 4, 8, and 16, block size over 32, 64, and 128, and the B2 candidate budget over 100, 1,000, and 10,000.
- The reference case uses `nprobe=8`, `block_size=64`, and `candidate_budget=100`. The default anchored grid changes one parameter at a time and includes the reference case once per predicate. This gives 56 scenarios per dataset and profile. The full factorial grid gives 216 and measures interactions among those three parameters.
- The default configuration requests 100 held-out queries, five warm-up queries, and three timed repetitions. The published small run used 20 queries, two warm-up queries, and two repetitions. The published medium run used 10 queries, one warm-up query, and one repetition. The order of B2–B4 rotates across queries and repetitions. FAISS uses one thread. The runner defaults common BLAS thread controls to one when the environment does not set them and records their values.

Edit [experiment.json](../configs/experiment.json) or pass a JSON file with top-level overrides to the runner. Each overridden sweep must contain its anchor value. The suite plan records the resolved settings, workload sizes, scenarios, code hash, and execution environment.

## Ground truth and timing

B1 recomputes exact filtered neighbors for each dataset, size, and predicate. Its returned IDs and timing samples are reused across the search parameter settings that share that workload and predicate. The raw CSV associates each sample with its query and repetition. When comparing scenarios, identical B1 rows are referenced measurements from the same work and are not independent observations. A resumed suite may recompute B1 samples or build timings for remaining scenarios.

The B3 and B4 latency measurements include their production search work. The extra centroid lookup used to count the probed search space runs after timing. Build times are measured separately from query timings. The timed calls operate on an existing predicate mask, bitmap, or block summary. Their construction costs are recorded separately. Categorical query latency includes the predicate lookup, centroid probing, bitset intersections, ID eligibility checks, scoring, and ranking. Deriving benchmark category IDs from masks is recorded as `category_metadata_seconds`. The `pabp_build_seconds` measurement covers the bitset build, reused for all selectivities at the same distribution and block size.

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

The MacBook Air was used for the historical small and medium profiles and for separate categorical runs. The scale profile targets one million vectors for four families and 600,000 for Cohere. [Reproduction workflow](REPRODUCIBILITY.md) Prepare and execute one family at a time. Keep datasets outside Git and copy results from hosted storage after the run. The checkout's current acquisition and evaluation checklist is in [DATA_STATUS.md](DATA_STATUS.md).

ANN-Benchmarks source queries are selected from the `test` split. Cohere uses a fixed query prefix of the last pinned Simple English shard and a base prefix from the preceding shards. This keeps queries disjoint from the index and fixed as the base grows. Source IDs, array checksums, dimensions, and metrics are recorded in the prepared manifest. Cohere vectors and queries are precomputed source embeddings.

A scenario directory appears once its raw CSV, summaries, and run manifest have been written. Resume with the saved suite name, code, settings, and inputs. CPU and session are recorded per scenario. Use separate run IDs for different machines and report latency by host. To analyze a partial run, use the export stage and retain the completion count in `analysis.md`.
