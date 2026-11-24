# PABP research

This directory contains the experiment runner, configuration, data preparation, reproducibility notebook, formulas and measured results. Run the commands from the repository root. The public query interface is in the installed `pabp` library. [Public quick start](../README.md#use-pabp-with-your-data)

| What you want to inspect | Where to start |
| --- | --- |
| Inputs, outputs and code for each search block | [Method contracts](docs/BLOCKS.md) |
| Why the algorithm, hardware limits and parameter values were chosen | [Engineering and experimental rationale](docs/DESIGN_RATIONALE.md) |
| Shared controls, selectivity and metadata generation | [Experimental protocol](docs/EXPERIMENTS.md) |
| Where the query vectors came from and how many were used | [Query inputs and selection](docs/EXPERIMENTS.md#query-inputs-and-selection) |
| Machine used and an actual query worked through the metrics | [Hardware and query output](docs/RESULTS.md#hardware-and-timing-environment) |
| Implemented execution plan | [Scalability configuration](configs/scalability.json) |
| Every measured combination by family, indexed count and parameter | [560 completed scenarios](results/scalability_validation/measured_scenarios.csv) |
| Latency, recall and pruning observations | [Results](docs/RESULTS.md) |
| Formulas and pseudomathematical definitions | [Algorithm and measurement formulas](docs/FORMULAS.md) |
| Run named datasets or your own arrays, audit, plot and resume | [Reproduction commands](docs/REPRODUCIBILITY.md) |
| CPU execution in Colab | [Colab notebook](notebooks/filtered_search_colab.ipynb) |

![Benchmark block diagram](docs/figures/evaluation_blocks.svg)

[Editable benchmark diagram](docs/figures/evaluation_blocks.drawio) · [Dataset origins and splits](docs/DATA_STATUS.md)

The runner executes B1–B4 with the same ground truth, queries, vector count, distance metric and eligible rows. B2 alone uses a candidate budget. PABP alone uses a block size. B2–B4 use the same IVF and `nprobe` within each scenario.
