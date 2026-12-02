# Five-size nprobe sweep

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
