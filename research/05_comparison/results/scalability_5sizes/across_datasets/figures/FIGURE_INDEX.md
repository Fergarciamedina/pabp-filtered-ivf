# Five-dataset figures

The same four methods are compared for all five dataset families. Figures are split by generated metadata distribution so results are easier to locate.

- [Random metadata](random/) — eligibility is assigned without using vector values.
- [Correlated metadata](correlated/) — eligibility is based on a seeded projection of the vectors.
- [Shared build and memory figures](shared/) — these measurements do not vary by metadata distribution.

Within each distribution folder, filenames identify the metric, indexed vector count, and selectivity where applicable. Figures use separate panels for datasets; raw latency values are not pooled across vector families.
