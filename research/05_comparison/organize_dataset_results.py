"""Create method/dataset and per-dataset result views from a completed suite."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


METHODS = {
    "exact_prefilter": ("B1", "Exact pre-filter"),
    "ivf_postfilter": ("B2", "IVF post-filter"),
    "faiss_bitmap": ("B3", "FAISS bitmap"),
    "pabp": ("B4", "PABP"),
}
METHOD_DIRS = {
    "exact_prefilter": "01_exact_prefilter",
    "ivf_postfilter": "02_ivf_postfilter",
    "faiss_bitmap": "03_faiss_bitmap",
    "pabp": "04_pabp",
}
DATASETS = {
    "sift_128": ("SIFT", "Image descriptors", 128, "L2"),
    "gist_960": ("GIST", "Image descriptors", 960, "L2"),
    "deep_96": ("Deep", "Learned image features", 96, "Inner product on normalized vectors"),
    "glove_100": ("GloVe", "Word embeddings", 100, "Inner product on normalized vectors"),
    "cohere_wikipedia": ("Cohere Wikipedia", "Text embeddings", 1024, "Inner product on normalized vectors"),
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def organize(project_root: Path, campaign_summary: Path) -> None:
    method_rows = load_rows(campaign_summary / "suite_summary.csv")
    knn_rows = load_rows(campaign_summary / "knn_reference_summary.csv")
    all_methods = load_rows(campaign_summary / "reference_comparison.csv")
    repo = project_root

    for dataset, (dataset_title, family, dimension, metric) in DATASETS.items():
        dataset_methods = [row for row in method_rows if row["dataset"] == dataset]
        dataset_knn = [row for row in knn_rows if row["dataset"] == dataset]
        for method, (code, method_title) in METHODS.items():
            rows = [row for row in dataset_methods if row["method"] == method]
            folder = repo / "research" / METHOD_DIRS[method] / dataset
            csv_path = folder / f"{code}_{dataset.upper()}_METRICS.csv"
            md_path = folder / f"{code}_{dataset.upper()}_RESULTS.md"
            write_rows(csv_path, rows)
            md_path.write_text(
                f"""# {code} {method_title} results on {dataset_title}

Dataset family: {family}. Vector dimension: {dimension}. Distance: {metric}.

This page records the {code} results for this dataset. The campaign uses nested indexed prefixes of 50k, 100k, 150k, 200k and 250k rows; 100 held-out queries; three timed repetitions; selectivities of 50%, 10%, 1% and 0.1%; and both random and vector-correlated metadata. All other methods use the same dataset rows, queries and predicates in the matching scenarios.

The dataset-specific measurements are in [{csv_path.name}]({csv_path.name}). Columns include Recall@10 against exact filtered KNN, completeness, p50/p95 latency, sequential QPS and method-specific work/build measurements. Read the [shared metric definitions](../../05_comparison/metrics/METRIC_CATALOG.md) for formulas and counter semantics.

The same-dataset four-method comparison is split by metadata distribution: [random](../../05_comparison/results/scalability_5sizes/by_dataset/{dataset}/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/{dataset}/correlated/DISTRIBUTION_RESULTS.md). The [dataset comparison index](../../05_comparison/results/scalability_5sizes/by_dataset/{dataset}/{dataset.upper()}_METHOD_COMPARISON.md) links both. The reusable implementation is documented in [the code guide](../../../src/{METHOD_DIRS[method]}/{method}/CODE_GUIDE.md); the method study is [here](../STUDY.md).
""",
                encoding="utf-8",
            )

        knn_folder = repo / "research" / "00_knn_reference" / dataset
        knn_csv = knn_folder / f"KNN_{dataset.upper()}_REFERENCE.csv"
        knn_md = knn_folder / f"KNN_{dataset.upper()}_RESULTS.md"
        write_rows(knn_csv, dataset_knn)
        knn_md.write_text(
            f"""# KNN reference results on {dataset_title}

Dataset family: {family}. Vector dimension: {dimension}. Distance: {metric}.

The exact KNN reference scores the full indexed prefix and applies each scenario's eligibility mask to produce exact filtered top-10 results. This reference validates B1 and supplies ground truth for Recall@10; it is not a fifth competing method. The measured reference-scan summary for this dataset is in [{knn_csv.name}]({knn_csv.name}).

The KNN scan cost is available by [random](../../05_comparison/results/scalability_5sizes/by_dataset/{dataset}/random/DISTRIBUTION_RESULTS.md) and [correlated](../../05_comparison/results/scalability_5sizes/by_dataset/{dataset}/correlated/DISTRIBUTION_RESULTS.md) workload. See the [KNN reference method description](../STUDY.md) and [shared metric catalog](../../05_comparison/metrics/METRIC_CATALOG.md).
""",
            encoding="utf-8",
        )

        compare_folder = repo / "research" / "05_comparison" / "results" / "scalability_5sizes" / "by_dataset" / dataset
        compared = [row for row in all_methods if row["dataset"] == dataset]
        write_rows(compare_folder / f"{dataset.upper()}_METHOD_COMPARISON.csv", compared)
        write_rows(compare_folder / f"{dataset.upper()}_KNN_REFERENCE.csv", dataset_knn)
        distribution_links = []
        for distribution in ("random", "correlated"):
            other_distribution = "correlated" if distribution == "random" else "random"
            distribution_folder = compare_folder / distribution
            distribution_methods = [row for row in compared if row["distribution"] == distribution]
            distribution_knn = [row for row in dataset_knn if row["distribution"] == distribution]
            write_rows(distribution_folder / f"{dataset.upper()}_{distribution.upper()}_METHOD_COMPARISON.csv",
                       distribution_methods)
            write_rows(distribution_folder / f"{dataset.upper()}_{distribution.upper()}_KNN_REFERENCE.csv",
                       distribution_knn)
            (distribution_folder / "DISTRIBUTION_RESULTS.md").write_text(
                f"""# {dataset_title}: {distribution} metadata results

This folder contains the {distribution} metadata scenarios for {dataset_title}, separated from the {other_distribution} workload. It includes 20 four-method scenarios (five vector counts × four selectivities), their per-method measurements, and the exact KNN reference costs. All four methods use the same predicate within each scenario.

- [B1–B4 comparison]({dataset.upper()}_{distribution.upper()}_METHOD_COMPARISON.csv)
- [Exact KNN reference cost]({dataset.upper()}_{distribution.upper()}_KNN_REFERENCE.csv)
- [Shared metric definitions](../../../../../metrics/METRIC_CATALOG.md)
- [Dataset comparison index](../{dataset.upper()}_METHOD_COMPARISON.md)
""",
                encoding="utf-8",
            )
            distribution_links.append(f"- [{distribution.capitalize()}](./{distribution}/DISTRIBUTION_RESULTS.md)")
        method_links = "\n".join(
            f"- [{code} {title} results](../../../../../{METHOD_DIRS[method]}/{dataset}/{code}_{dataset.upper()}_RESULTS.md)"
            for method, (code, title) in METHODS.items()
        )
        (compare_folder / f"{dataset.upper()}_METHOD_COMPARISON.md").write_text(
            f"""# {dataset_title}: four-method comparison

Dataset family: {family}. Vector dimension: {dimension}. Distance: {metric}.

This directory compares B1–B4 on the same dataset, indexed prefixes, query set, metadata predicates and search settings. It contains 160 method-scenario rows (40 scenarios × four methods) and a separate 40-row KNN reference summary. The KNN file reports reference cost; KNN is not included in method ranking. Open one distribution folder to see only its 20 scenarios.

- [Four-method measurements]({dataset.upper()}_METHOD_COMPARISON.csv)
- [KNN reference cost]({dataset.upper()}_KNN_REFERENCE.csv)
- [Shared formulas and definitions](../../../../metrics/METRIC_CATALOG.md)

## Results by metadata distribution

{chr(10).join(distribution_links)}

The method result pages for this dataset also link to both distribution-specific comparisons.

## Method-specific results

{method_links}
""",
            encoding="utf-8",
        )

    across = repo / "research" / "05_comparison" / "results" / "scalability_5sizes" / "across_datasets"
    across.mkdir(parents=True, exist_ok=True)
    write_rows(across / "FIVE_DATASET_METHOD_COMPARISON.csv", all_methods)
    dataset_links = "\n".join(
        f"- [{title}](../by_dataset/{name}/{name.upper()}_METHOD_COMPARISON.md)"
        for name, (title, _, _, _) in DATASETS.items()
    )
    (across / "FIVE_DATASET_COMPARISON.md").write_text(
        f"""# Five-dataset comparison

The same B1–B4 protocol was applied separately to all five dataset families. Each dataset has its own vector dimension, source type and registered distance metric. Results remain grouped by dataset in the linked pages; the comparison figures use separate dataset panels and do not pool raw latencies across different vector dimensions.

- [Combined four-method table](FIVE_DATASET_METHOD_COMPARISON.csv)
- [Campaign plan, detailed summaries and audit](../campaign_summary/ANALYSIS.md)
- [Figures grouped by metadata distribution](figures/FIGURE_INDEX.md)

## Per-dataset comparisons

{dataset_links}
""",
        encoding="utf-8",
    )

    scale_root = across.parent
    (scale_root / "CAMPAIGN_MAP.md").write_text(
        """# Five-dataset evaluation map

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
""",
        encoding="utf-8",
    )

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--campaign-summary", type=Path, required=True)
    args = parser.parse_args()
    organize(args.project_root.resolve(), args.campaign_summary.resolve())
    print(f"Created per-method and per-dataset views under {args.project_root / 'research'}")


if __name__ == "__main__":
    main()
