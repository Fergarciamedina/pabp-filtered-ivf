# Five-dataset evaluation map

This campaign evaluates each dataset independently. Within every dataset and indexed size, it creates two controlled metadata workloads, runs the four methods on the same query and eligible IDs, and compares each result with exact filtered KNN.

```mermaid
flowchart TD
    DATASETS["Five vector datasets"] --> DATASET["Select one dataset"]
    DATASET --> SIZE["Choose N: 50k, 100k, 150k, 200k, 250k"]
    SIZE --> DIST{"Metadata distribution"}
    DIST --> RANDOM["Random eligibility"]
    DIST --> CORRELATED["Vector-correlated eligibility"]
    RANDOM --> SELECT["Selectivity: 50%, 10%, 1%, 0.1%"]
    CORRELATED --> SELECT
    SELECT --> INPUTS["Same vectors, query, predicate, k=10"]
    INPUTS --> KNN["Exact KNN reference: score full prefix, then filter"]
    INPUTS --> METHODS["Run B1, B2, B3 and B4 independently"]
    KNN --> METRICS["Recall@10 and comparison metrics"]
    METHODS --> METRICS
    METRICS --> RESULTS["Results grouped by dataset and distribution"]
```

The two distribution folders are **workload variants**, not separate vector datasets. At each dataset/size/selectivity point, B1–B4 receive equivalent eligibility. KNN supplies exact filtered top-k IDs for quality measurement; it is not a fifth competing method.

## Follow the results

- [Five-dataset comparison](across_datasets/FIVE_DATASET_COMPARISON.md) links to each dataset.
- [Per-dataset comparisons](across_datasets/FIVE_DATASET_COMPARISON.md#per-dataset-comparisons) lead to `by_dataset/<dataset>/`.
- Each dataset page links to `random/` and `correlated/`, with separate method-comparison and KNN-reference CSVs.
- [Figures by distribution](across_datasets/figures/FIGURE_INDEX.md) separates random, correlated and distribution-independent plots.
- [Campaign audit and counts](campaign_summary/ANALYSIS.md) records the completed run.

## Scenario count

Five datasets × five indexed sizes × two metadata distributions × four selectivities = **200 scenarios**. Each scenario runs four methods, for 800 method-scenario summaries. Exact KNN supplies the reference for each scenario and is reported separately.
