# Comparison code catalog

These scripts support the shared B1–B4 evaluation. They generate or load aligned inputs, run scenarios, record measurements and interpret outputs. They do not replace the reusable method implementations in `src/`.

| File | Role | Main connection |
|---|---|---|
| [`run_scalability.py`](run_scalability.py) | Main command-line workflow: resolves workloads, acquires/stages data, manages resources, runs or resumes experiment suites and exports results. | Calls the benchmark, input preparation and suite modules. |
| [`experiment_suite.py`](experiment_suite.py) | Expands a JSON configuration into shared and one-factor-at-a-time experimental scenarios. | Used by the main runner. |
| [`benchmark_cases.py`](benchmark_cases.py) | Builds a shared IVF index, prepares B1–B4 inputs, times searches, checks exact results and writes per-case records. | Calls all four method implementations under `src/`. |
| [`prepare_datasets.py`](prepare_datasets.py) | Acquires and prepares the five named dataset families, including Cohere Parquet data. | Called by the runner and input preparation. |
| [`prepare_hdf5.py`](prepare_hdf5.py) | Reads source HDF5 arrays into prepared float32 arrays and calculates file checksums. | Called by dataset preparation. |
| [`scalability_inputs.py`](scalability_inputs.py) | Selects source assets and prefixes, stages arrays, computes checksums, and generates deterministic random or vector-correlated eligibility workloads. | Called by the runner and custom-data evaluator. |
| [`runtime_resources.py`](runtime_resources.py) | Estimates memory/disk needs and checks available resources before expensive runs. | Called by the runner and custom-data evaluator. |
| [`provenance.py`](provenance.py) | Fingerprints relevant source code so each campaign records which implementation produced it. | Called by the runner and benchmark. |
| [`summarize.py`](summarize.py) | Aggregates per-query records into method/scenario summaries and output tables. | Called during suite execution/export. |
| [`audit_results.py`](audit_results.py) | Recomputes result-quality and consistency checks from saved suite outputs. | Run after a campaign; does not require raw vectors for completed outputs. |
| [`visualize_results.py`](visualize_results.py) | Generates comparison plots from saved summaries. | Run after audit/export. |
| [`summarize_nprobe_sweep.py`](summarize_nprobe_sweep.py) | Exports per-dataset nprobe 4/16 results and plots them with the existing nprobe 8 scalability anchor. | Keeps the search-depth sensitivity study separate from the size-scaling campaign. |
| [`search_custom_data.py`](search_custom_data.py) | Runs a one-size B1–B4 comparison on caller-supplied arrays and either real categories, a mask or generated predicates. | Optional general-purpose evaluator; separate from the five-dataset campaign. |

The lecture diagram generator is in [`architecture/build_stage_diagrams.py`](architecture/build_stage_diagrams.py). It creates the shared system and method SVGs from stage definitions. The test file is [`../../tests/test_categorical_blocks.py`](../../tests/test_categorical_blocks.py).

See the [four-method comparison guide](FOUR_METHOD_COMPARISON_GUIDE.md) for the recommended workflow, the [benchmark protocol](BENCHMARK_PROTOCOL.md) for experimental semantics, and the [reproduction guide](REPRODUCTION_GUIDE.md) for commands.
