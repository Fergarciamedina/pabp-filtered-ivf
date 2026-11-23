# Research requirements and status

The evaluation currently focuses on the `small` and `medium` profiles. The instructor's general dataset section requires five approved families. A separate final report section mentions at least three. The stricter five-family requirement guides this evaluation.

| Requirement | Current evidence | Remaining work |
| --- | --- | --- |
| Filtered vector indexing and selectivity | PABP and B1–B3 are implemented. Both profiles cover four selectivities and random and correlated synthetic predicates. | Explain the actual predicate-specific Boolean block summaries and their construction cost in the report. |
| Five approved dataset families | SIFT, GIST, Deep, GloVe, and Cohere are represented at both selected sizes. | Check the final dataset choices against the instructor's approved list and cite the sources. |
| At least two meaningful baselines | Exact pre-filtering, IVF post-filtering, and FAISS bitmap filtering were evaluated with PABP. | Select report-ready comparisons from [RESULTS.md](RESULTS.md), alongside recall and completeness. |
| Quantitative evaluation across parameters | 560 scenarios cover the two profiles, five families, two metadata distributions, four selectivities, and parameter sweeps. The repository includes scenario summary CSVs, tables, and figures. Original per-query records and manifests remain with the experiment artifacts. | Interpret the measured results and select representative configurations for the report. |
| Correctness and ground truth | B1 produces predicate-specific exact neighbors. B3 and B4 returned identical ID sets in the recorded runs. Independent float64 checks covered the first query in 80 reference predicate configurations. | State the scope of these checks and the treatment of numerical ties. |
| Recall and performance | Recall, completeness, p50/p95 latency, sequential QPS, build times, block skipping, and work estimates were recorded. | Discuss query-sample limitations and method-specific counting rules. Peak RSS is process-wide, not isolated index memory. Distance computations and exact index size were not measured. |
| Six-page ACM report | A preliminary results brief and figures are available in the repository. | Write and format the report in the official ACM proceedings template, no more than six pages excluding references. Review presentation and language. |
| Original architecture figure | An original architecture diagram is in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md). | Export and review its rendering for the report. |
| Original implementation figure | An implementation diagram is in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md). | Export and review its rendering for the report. |
| Analysis and lessons | Quantitative CSVs and preliminary tables are available. | Explain observed trade-offs, limitations, unexpected results, and 2–4 evidence-supported technical lessons. |
| Contribution table | Required for team projects. | Include a contribution table if the submission is a team project. |
| GitHub and reproducibility | Repository contains source, dependencies, setup, preparation and benchmark scripts, and usage instructions. | Validate clean installation and one end-to-end reproduction on another machine or environment. Include the repository link in the final report. Docker or an automated installer is recommended by the guidelines. |
| Final presentation | Results and the proposed method are available as inputs. | Prepare a presentation of approximately ten minutes and no more than eight slides, subject to instructor updates. Include problem, solution, implementation, evaluation, and trade-offs. |

## Evidence locations

- [Measurements table](../results_published/measurements.csv) combines the small and medium method summaries.
- [Scaling figure](../results_published/figures/scaling_latency.svg) compares reference settings across the two sizes. Small and medium use different numbers of queries and repetitions, so the plot is exploratory.
- [Results brief](../results_published/RESULTS.md) records the scope, findings, and limitations.
- Per-query records and run manifests remain with the original experiment artifacts and are not included in this repository.

## Limitations for final interpretation

The small run used 20 queries and two repetitions. Medium used 10 queries and one repetition. These are limited samples, especially for p95 latency. The exact filtered ground-truth spot check covers one query per reference predicate configuration rather than every query. Both metadata distributions are synthetic. The Python PABP prototype and native FAISS baseline have different runtime overheads, and the reported process peak RSS cannot isolate their individual memory consumption. The current results support a preliminary controlled comparison; state these limits explicitly and avoid extrapolating beyond the measured workloads.
