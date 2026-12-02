"""Export nprobe 4/16 results and compare them with the saved five-size nprobe=8 anchor."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = {
    "ivf_postfilter": ("B2", "IVF post-filter", "#d97706"),
    "faiss_bitmap": ("B3", "FAISS bitmap", "#167a91"),
    "pabp": ("B4", "PABP", "#bd3155"),
}
DATASETS = ("sift_128", "gist_960", "deep_96", "glove_100", "cohere_wikipedia")
SIZES = (50000, 100000, 150000, 200000, 250000)
SELECTIVITIES = (0.5, 0.1, 0.01, 0.001)
SWEEP_PROBES = (4, 16)
METRICS = (
    ("mean_recall_at_10", "Recall@10", "recall_at_10", False),
    ("p50_latency_ms", "p50 latency (ms)", "p50_latency", True),
    ("p95_latency_ms", "p95 latency (ms)", "p95_latency", True),
    ("qps_sequential", "Sequential QPS", "qps", True),
    ("block_skip_fraction", "PABP blocks skipped", "blocks_skipped", False),
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_distribution(rows: list[dict[str, str]], reference_rows: list[dict[str, str]], output: Path,
                      distribution: str) -> None:
    combined = [row for row in rows + reference_rows
                if row["distribution"] == distribution and float(row["selectivity"]) == 0.01]
    for metric, label, filename, logarithmic in METRICS:
        fig, axes = plt.subplots(5, 5, figsize=(15, 11), sharex=True, layout="constrained")
        for i, size in enumerate(SIZES):
            for j, dataset in enumerate(DATASETS):
                ax = axes[i, j]
                ax.set_title(dataset if i == 0 else "")
                ax.set_ylabel(f"N={size // 1000}k" if j == 0 else "")
                ax.grid(alpha=0.2)
                for method, (_, title, color) in METHODS.items():
                    if metric == "block_skip_fraction" and method != "pabp":
                        continue
                    values = sorted(
                        (int(row["nprobe"]), float(row[metric])) for row in combined
                        if row["dataset"] == dataset and int(row["vector_count"]) == size
                        and row["method"] == method
                    )
                    if values:
                        x, y = zip(*values)
                        ax.plot(x, y, marker="o", color=color, label=title)
                if logarithmic and metric != "mean_recall_at_10":
                    ax.set_yscale("log")
                if i == len(SIZES) - 1:
                    ax.set_xlabel("nprobe")
                if i == 0 and j == len(DATASETS) - 1:
                    ax.legend(loc="best", fontsize=7)
        fig.suptitle(f"{label} vs nprobe · {distribution} metadata · 1% selectivity")
        output.mkdir(parents=True, exist_ok=True)
        figure = output / f"{filename}_by_nprobe_s0100_{distribution}.svg"
        fig.savefig(figure, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)


def export(suite: Path, project_root: Path) -> None:
    current = read_rows(suite / "suite_summary.csv")
    methods = [row for row in current if row["method"] in METHODS and int(row["nprobe"]) in SWEEP_PROBES]
    expected_new = len(DATASETS) * len(SIZES) * len(SELECTIVITIES) * 2 * len(METHODS) * 2
    if len(methods) != expected_new:
        raise ValueError(f"Expected {expected_new} B2–B4 nprobe 4/16 summaries, found {len(methods)}")

    reference_file = project_root / "research/05_comparison/results/scalability_5sizes/campaign_summary/suite_summary.csv"
    reference = [row for row in read_rows(reference_file)
                 if row["method"] in METHODS and int(row["nprobe"]) == 8
                 and int(row["nlist"]) == 128 and int(row["block_size"]) == 64
                 and int(row["candidate_budget"]) == 100]
    expected_reference = len(DATASETS) * len(SIZES) * len(SELECTIVITIES) * 2 * len(METHODS)
    if len(reference) != expected_reference:
        raise ValueError(f"Expected {expected_reference} saved nprobe=8 anchor summaries, found {len(reference)}")

    output = project_root / "research/05_comparison/results/sweep/nprobe_5sizes_4_16"
    summary = output / "campaign_summary"
    write_rows(summary / "nprobe_4_16_methods.csv", methods)
    for dataset in DATASETS:
        for distribution in ("random", "correlated"):
            split = [row for row in methods if row["dataset"] == dataset and row["distribution"] == distribution]
            folder = output / "by_dataset" / dataset / distribution
            write_rows(folder / "METHOD_RESULTS_NPROBE_4_16.csv", split)
            (folder / "METHOD_RESULTS.md").write_text(
                f"""# {dataset}: {distribution} metadata nprobe results

This folder contains B2, B3 and PABP measurements at `nprobe=4` and `16` for all five indexed sizes and four selectivities. B1 and KNN do not use `nprobe`; the exact KNN reference in the run validates recall. The `nprobe=8` comparison point is read from the [five-size scalability summary](../../../../../scalability_5sizes/campaign_summary/suite_summary.csv) and is not copied into this folder.

- [B2–B4 measurements for nprobe 4 and 16](METHOD_RESULTS_NPROBE_4_16.csv)
- [Experiment overview](../../../CAMPAIGN_MAP.md)
""",
                encoding="utf-8",
            )

    for distribution in ("random", "correlated"):
        plot_distribution(methods, reference, output / "across_datasets/figures" / distribution, distribution)
    (output / "across_datasets/figures/FIGURE_INDEX.md").write_text(
        """# nprobe sweep figures

Each plot shows B2, B3 and PABP at nprobe 4, 8 and 16, with one panel per dataset and indexed size. The nprobe=8 points come from the existing five-size campaign; new measurements are nprobe 4 and 16. Figures use 1% selectivity for readability. The CSV tables include all four selectivities.

- [Random metadata figures](random/)
- [Correlated metadata figures](correlated/)
""",
        encoding="utf-8",
    )
    (output / "CAMPAIGN_MAP.md").write_text(
        """# Five-size nprobe sweep

This is a query-parameter sensitivity study alongside the five-size scalability campaign. It keeps the indexed sizes, datasets, metadata distributions, selectivities and query count aligned with that campaign. It measures only the new nprobe values 4 and 16; nprobe 8 is reused from the current five-size results.

```text
research/05_comparison/results/sweep/nprobe_5sizes_4_16/
├── campaign_summary/       # Curated B2–B4 summaries for nprobe 4 and 16
├── by_dataset/<dataset>/
│   ├── random/              # Random metadata results
│   └── correlated/          # Vector-correlated metadata results
└── across_datasets/figures/ # nprobe curves; 1% selectivity panels
```

- [Analysis and protocol](campaign_summary/ANALYSIS.md)
- [Figures by metadata distribution](across_datasets/figures/FIGURE_INDEX.md)
- [Five-dataset scalability anchor at nprobe 8](../../scalability_5sizes/CAMPAIGN_MAP.md)

Each dataset/distribution CSV contains all sizes and selectivities. B1 exact pre-filter and KNN are references, not nprobe-varying methods. `nprobe` applies to B2, B3 and PABP. Shared IVF/PABP build and memory measurements remain in the main scalability campaign because the sweep changes search depth, not index construction.
""",
        encoding="utf-8",
    )
    analysis_rows = []
    for distribution in ("random", "correlated"):
        for method, (_, label, _) in METHODS.items():
            for probe in (4, 8, 16):
                group = [
                    row for row in methods + reference
                    if row["distribution"] == distribution
                    and row["method"] == method
                    and int(row["nprobe"]) == probe
                    and float(row["selectivity"]) == 0.01
                ]
                if len(group) != len(DATASETS) * len(SIZES):
                    raise ValueError(
                        f"Expected 25 1% scenarios for {distribution}/{method}/nprobe={probe}, found {len(group)}"
                    )
                recall = statistics.median(float(row["mean_recall_at_10"]) for row in group)
                p50 = statistics.median(float(row["p50_latency_ms"]) for row in group)
                analysis_rows.append(
                    f"| {distribution} | {label} | {probe} | {recall:.3f} | {p50:.4f} |"
                )
    analysis_table = "\n".join(analysis_rows)
    (summary / "ANALYSIS.md").write_text(
        f"""# Five-size nprobe sweep results

The sweep ran B2 IVF post-filter, B3 FAISS bitmap and B4 PABP at `nprobe=4` and `16`. It covered five datasets, five indexed sizes, both metadata distributions and four selectivities, producing {len(methods)} method summaries across 400 new scenarios. Each setting used 100 held-out queries and three repetitions.

The `nprobe=8` anchor was not rerun or copied into the CSV. Figures join its existing B2–B4 rows from the main [five-size scalability summary](../../../scalability_5sizes/campaign_summary/suite_summary.csv). B1 and exact KNN do not vary with `nprobe`; the run's exact KNN reference supplies the filtered ground truth for Recall@10, and B1 checks the same exact filtered result. Full-base score scans and B1 samples are shared across the matching probe settings in the benchmark run.

The detailed run and per-query IDs are in the ignored local suite `results/local_archive/suites/nprobe_5sizes_4_16/`. The curated [B2–B4 table](nprobe_4_16_methods.csv) has only the new probe values. Dataset/distribution views are under `../by_dataset/`; [figures](../across_datasets/figures/FIGURE_INDEX.md) show the 1% selectivity reference slice, while the CSV includes every configured selectivity.

The index and block build parameters remain fixed at `nlist=128`, block size 64 and candidate budget 100. Build time and memory are therefore reported with the main scalability results, not repeated as nprobe outcomes.

## Measured 1% selectivity comparison

The table reports the median across 25 scenario-level summaries per distribution (five datasets × five indexed sizes). Recall is each scenario's mean over its 100 queries; p50 is the recorded per-scenario query-latency median. The `nprobe=8` rows reuse the existing scalability campaign.

| Metadata | Method | nprobe | Median Recall@10 | Median p50 (ms) |
|---|---|---:|---:|---:|
{analysis_table}

Increasing `nprobe` raised median recall for B3 and PABP in both metadata distributions, while their median p50 latency also increased. B2 recall stayed near 0.1 for random metadata and 0.07 for correlated metadata across the three probe values. These are medians across scenario summaries, not pooled query-level estimates; consult the per-scenario CSVs for dataset- and size-specific results.
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    export(args.suite.resolve(), args.project_root.resolve())


if __name__ == "__main__":
    main()
