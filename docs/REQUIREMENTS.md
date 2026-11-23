# Research requirements and status

The evaluation preserves the historical small and medium runs, earlier categorical bitset measurements, and local validation of the indexed-count protocol. The instructor's general dataset section requires five approved families. A separate final report section mentions at least three. The stricter five-family requirement guides this evaluation.

| Requirement | Current evidence | Remaining work |
| --- | --- | --- |
| Filtered vector indexing and selectivity | PABP and B1–B3 are implemented. Both profiles cover four selectivities and random and correlated synthetic predicates. | Distinguish the historical and categorical implementations when reporting costs. |
| Five approved dataset families | SIFT, GIST, Deep, GloVe, and Cohere are represented at both selected sizes. | The full matched prefix campaign remains pending on Colab CPU. |
| At least two meaningful baselines | Exact pre-filtering, IVF post-filtering, and FAISS bitmap filtering were evaluated with PABP. | Select report-ready comparisons from [RESULTS.md](RESULTS.md), alongside recall and completeness. |
| Quantitative evaluation across parameters | 560 scenarios cover the two profiles, five families, two metadata distributions, four selectivities, and parameter sweeps. Earlier categorical runs add 448 scenarios. The indexed-count validation adds 560 scenarios across five families and two sizes. The repository includes summary CSVs, tables, figures, and the validation audit. Original per-query records and manifests remain with the experiment artifacts. | Interpret the measured results and select representative configurations for the report. |
| Correctness and ground truth | B1 produces exact filtered neighbors. B3 and B4 returned identical sets in the recorded categorical runs. The auditor verified recall and completeness from raw IDs. | State the scope of these checks and the treatment of numerical ties. |
| Recall and performance | Recall, completeness, p50/p95 latency, sequential QPS, build times, block skipping, and work estimates were recorded. | Discuss query-sample limitations and method-specific counting rules. Peak RSS is process-wide, not isolated index memory. Categorical runs record serialized IVF bytes and auxiliary payload sizes. Direct distance counts are outside the current measurement set. |
| Six-page ACM report | A preliminary results brief and figures are available in the repository. | Write and format the report in the official ACM proceedings template, no more than six pages excluding references. Review presentation and language. |
| Original architecture figure | An original architecture diagram is in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md). | SVG is available for inclusion when writing the report. |
| Original implementation figure | An implementation diagram is in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md). | SVG is available for inclusion when writing the report. |
| Analysis and lessons | Quantitative CSVs and preliminary tables are available. | Explain observed trade-offs, limitations, unexpected results, and 2–4 evidence-supported technical lessons. |
| Contribution table | Required for team projects. | Include a contribution table if the submission is a team project. |
| GitHub and reproducibility | Repository contains source, dependencies, setup, preparation and benchmark scripts, and usage instructions. | Local staging and resume were exercised. Execute the authenticated Colab campaign with the full query protocol. Include the repository link in the final report. Docker or an automated installer is recommended by the guidelines. |
| Final presentation | Results and the proposed method are available as inputs. | Prepare a presentation of approximately ten minutes and no more than eight slides, subject to instructor updates. Include problem, solution, implementation, evaluation, and trade-offs. |

## Evidence locations

- [Measurements table](../results_published/measurements.csv) combines the small and medium method summaries.
- [Scaling figure](../results_published/figures/scaling_latency.svg) compares reference settings across the two sizes. Small and medium use different numbers of queries and repetitions, so the plot is exploratory.
- [Results and figure index](RESULTS.md) covers both implementations.
- [Reproduction workflow](REPRODUCIBILITY.md) describes the Colab campaign and checkpoints.
- Per-query records and run manifests remain with the original experiment artifacts and are not included in this repository.

## Limitations for final interpretation

The small run used 20 queries and two repetitions. Medium used 10 queries and one repetition. These are limited samples, especially for p95 latency. The exact filtered ground-truth spot check covers one query per reference predicate configuration rather than every query. Both metadata distributions are synthetic. The Python PABP prototype and native FAISS baseline have different runtime overheads, and the reported process peak RSS cannot isolate their individual memory consumption. The current results support a preliminary controlled comparison; state these limits explicitly and avoid extrapolating beyond the measured workloads.
