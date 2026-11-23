# Small and medium experimental brief

The M4 MacBook Air evaluation covers SIFT, GIST, Deep, GloVe, and Cohere at the small and medium profile sizes. It compares B1–B4 across four selectivities, two synthetic metadata distributions, and an anchored parameter sweep with 56 scenarios per dataset and profile. In total, 560 scenarios and 2,240 method summaries were recorded.

Small uses 20 queries and two repetitions. Medium uses 10 queries and one repetition. These sample sizes limit the precision of tail latency and the comparability of timing across scales. The published measurements table contains the per-method scenario summaries. Per-query measurements and run manifests remain with the original experiment artifacts.

B3 and PABP returned identical ID sets across the recorded comparisons. Independent float64 exhaustive scoring verified the first query in each of 80 reference predicate configurations. This is a spot check rather than exhaustive independent validation of every query.

For the small reference configuration with block size 64 and nprobe 8, block skipping across dataset and distribution combinations ranged from 0–5.3% at 50% selectivity, 0.5–54.6% at 10%, 53.3–92.2% at 1%, and 93.1–99.3% at 0.1%. Median latency ratios B3/PABP ranged from 0.12–0.32 at 50% and 0.76–1.89 at 0.1%. Ratios above one indicate lower PABP median latency. This variation is consistent with changing block skipping and overhead, but the measurements do not isolate causality.

Process peak RSS reached 4.24 GB in the four-dataset medium run. RSS is cumulative within a process and cannot isolate the memory of each method or index. B3 runs in native FAISS while PABP includes Python work. The B2 examined-ID count covers returned candidates rather than the full IVF scan. Exact distance computation counts and isolated index size were not measured. The predicates are synthetic.

Use `measurements.csv`, `figures/scaling_latency.svg`, and the original suite files to choose figures and report values. The figure uses random predicates at 1% selectivity and the reference IVF parameters. Its timing comparisons are exploratory because query counts and repetitions differ across the two sizes. The final ACM report should present recall alongside latency and explain these limitations.

See [four-method results](../docs/RESULTS.md) for comparison tables, recall figures, and latency figures.

## Reproduction record

The recorded runs used the benchmark implementation at Git commit `cff7474` and the settings in `configs/local_evaluation.json` and `configs/medium_evaluation.json`. The current code provides a reorganized entry point and preserves the underlying methods. Reproducing the measurements requires preparing the source datasets and executing the experiment on the intended host. Original per-query artifacts and run manifests are not distributed in this repository.
