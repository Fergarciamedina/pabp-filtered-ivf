# Predicate-Aware Block Pruning for Filtered IVF Search

Predicate-Aware Block Pruning (PABP) studies whether categorical metadata summaries can reduce work during filtered search over dense IVF indexes. Each inverted list is divided into fixed-size blocks. A block is skipped only when its summary proves that it contains no vector satisfying the query predicate.

## Project status

The research design and proposal are complete. The public implementation, experiment runners, and measured results have not yet been added. Consequently, this checkout cannot currently reproduce benchmark results. See [the experiment protocol](docs/EXPERIMENTS.md) for the intended stages and measurement controls.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/pabp/` | Python package for dataset handling, IVF search, baselines, and PABP as implementation proceeds |
| `configs/profiles.json` | Target vector counts for small, medium, and large runs |
| `scripts/summarize.py` | Convert measured per-query CSV into `summary.csv` and `summary.md` |
| `docs/EXPERIMENTS.md` | Method, evaluation protocol, and completion criteria |
| `requirements.txt` | Initial runtime dependencies; versions must be validated and locked with the completed implementation |
| `../data/` | Local raw and prepared datasets, outside the Git repository |
| `results/` | Local indexes, per-query measurements, summaries, and figures, excluded from Git |

The local dataset directory is `project/data/`, alongside this repository. The `results/` directory is created by the workflow when needed and excluded from Git. Earlier planning notes and submitted artifacts are retained outside the repository in `project_archive/`.

Keep one dataset family at a time under `../data/<dataset_id>/`, with `source/` for downloaded files and `prepared/` for the selected vectors, queries, and provenance manifest. Results follow `results/<profile>/<dataset_id>/<run_id>/`. Every per-query record identifies its search method; separate method folders would duplicate data and make paired comparisons harder. See [the data and execution plan](docs/EXPERIMENTS.md#data-and-execution-plan).

## Workflow

1. **Prepare data:** obtain an approved dataset subset, record its source and checksum, and assign stable vector IDs.
2. **Generate predicates:** create reproducible random and vector-correlated categorical labels at each selectivity.
3. **Build search structures:** construct one IVF index and the block summaries used by PABP.
4. **Run comparisons:** evaluate exact pre-filtering, fixed-budget IVF post-filtering, FAISS bitmap filtering, and PABP on identical inputs.
5. **Analyze results:** retain per-query outputs and report quality, latency, search work, build time, and memory cost.

Each stage must validate its output before the next stage consumes it. No stage is marked complete solely by the presence of a directory.

## Environment

The planned implementation targets Python 3.11 on a CPU. Once the experiment scripts are present, install dependencies from the repository root:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency manifest is an initial specification, not a verified environment lock. Exact commands for obtaining data and reproducing search results will be documented here alongside the executable scripts. Until then, no benchmark command or result is implied.

Once measured per-query rows exist, create portable summaries with:

```bash
python scripts/summarize.py --input results/small/sift_128/run_001/raw.csv --output-dir results/small/sift_128/run_001
```

This command creates `summary.csv` and `summary.md`. The CSV schema is specified in the experiment protocol. The same command works on a local machine or in Colab, and the resulting small files can be copied back without transferring the dataset or index.

## Naming conventions

Use `snake_case` for Python modules, functions, configuration keys, and generated files. Name source modules by responsibility, such as `datasets.py`, `metadata.py`, `ivf.py`, `pabp.py`, and `evaluation.py`; add each only when implemented. Use stable dataset identifiers (`sift_128`, `gist_960`, `deep_96`, `glove_100`, `cohere_wikipedia`) and method identifiers (`exact_prefilter`, `ivf_postfilter`, `faiss_bitmap`, `pabp`) in configurations and result records. Include dataset, metadata distribution, selectivity, `nlist`, `nprobe`, block size, seed, and run ID in each result record rather than encoding the entire configuration in a filename.
