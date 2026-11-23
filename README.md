# Predicate-Aware Block Pruning for Filtered IVF Search

PABP divides FAISS IVF lists into consecutive blocks and stores a reusable 64-bit summary of the categories present in each block. During search, an intersection with the allowed categories determines whether a block can be skipped before any of its IDs are examined.

| Method | Search path |
| --- | --- |
| B1 · Exact pre-filter | Score all eligible vectors to compute exact filtered top 10. |
| B2 · IVF post-filter | Retrieve a fixed number of IVF candidates and filter their IDs. |
| B3 · FAISS bitmap | Apply an `IDSelectorBitmap` while searching the probed lists. |
| B4 · PABP | Skip incompatible blocks, then check and score candidates in surviving blocks. |

## Install

Use Python 3.11 on macOS or Linux and run the commands from the repository root. Automatic dataset acquisition requires `curl`.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
PYTHONPATH=src python -m unittest discover -s tests
```

## Run the benchmark

Keep one retained source per dataset. Place source files under `data/<dataset_id>/source/` or set `--data-dir` to an existing source store. The following example runs the validation protocol for SIFT at two indexed counts. `--download` fetches missing sources into the store.

```bash
python scripts/run_scalability.py --stage plan
python scripts/run_scalability.py --stage run --dataset sift_128 --config configs/scalability_validation.json --run-id sift_validation --download --resume
python scripts/audit_results.py --suite results/suites/sift_validation
python scripts/visualize_results.py --suite results/suites/sift_validation
```

[Dataset inventory and formats](docs/DATA_STATUS.md) · [Resolved defaults](configs/scalability.json)

The full protocol uses 100k, 250k, 500k, and 1M indexed vectors per family, with Cohere capped at 600k. It uses 100 fixed held-out queries and three timed repetitions at every size within each family. Use the full defaults with `--stage run` and a fresh run ID, or select **Run all** in the [Colab CPU notebook](notebooks/filtered_search_colab.ipynb). [Reproduction and resume](docs/REPRODUCIBILITY.md)

For user-supplied vectors, `scripts/search_custom_data.py` accepts float32 NumPy matrices for base and query vectors and an optional category column or predicate mask. [Custom vector example](docs/REPRODUCIBILITY.md#custom-vectors)

## Study materials

| Resource | Contents |
| --- | --- |
| [System design](docs/SYSTEM_DESIGN.md) | Block pruning architecture and software components |
| [Experimental protocol](docs/EXPERIMENTS.md) | Controlled variables, timing boundaries and metric definitions |
| [Measurements](docs/RESULTS.md) | Evaluation coverage, four-method tables, SVG figures and correctness audit |
| [Attribution](docs/ATTRIBUTION.md) | Related work, dataset provenance and software credits |
| [Search implementation](src/pabp/categorical_blocks.py) | Categorical summary construction and PABP query processing |
