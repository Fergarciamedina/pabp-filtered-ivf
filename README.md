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

## Query your own data

Install the importable library with `python -m pip install -e .`. Build the index once from a vector matrix and a category per row, then pass one query vector or a batch of query vectors.

```python
import numpy as np
from pabp import PABPIndex

vectors = np.column_stack((np.arange(9), np.zeros(9))).astype(np.float32)
categories = ["CT", "MRI", "CT", "MRI", "MRI", "MRI", "MRI", "MRI", "CT"]
index = PABPIndex(vectors, categories, nlist=1, block_size=3)
result, = index.search([0, 0], ["CT"], k=2, nprobe=1)
print(result.ids, result.scores, result.blocks_skipped)
# [0, 2] [0.0, 4.0] 1
```

For local files, give the query script a Parquet table with vector and category columns or a NumPy matrix with a row-aligned metadata CSV. Use the analysis dependencies above for Parquet support.

```bash
python scripts/query_pabp.py --data images.parquet --queries queries.npy \
  --vector-column embedding --category-column modality --id-column image_id \
  --allowed CT --k 10 --output hits.jsonl
```

Each JSON line contains the result IDs and scores for one query. The library accepts up to 64 distinct category values in one column. [File formats and output schema](docs/REPRODUCIBILITY.md#local-query-inputs)

## Run the benchmark

For a local dataset, pass `--base`, `--queries`, `--metric` and `--sizes` to the evaluation runner. Use the audit and visualization scripts to inspect its measurements. [Local evaluation](docs/REPRODUCIBILITY.md#evaluate-local-vectors)

To reproduce the published dataset protocol, keep one retained source per dataset. Place source files under `data/<dataset_id>/source/` or set `--data-dir` to an existing source store. The following example runs the validation protocol for SIFT at two indexed counts. `--download` fetches missing sources into the store.

```bash
python scripts/run_scalability.py --stage plan
python scripts/run_scalability.py --stage run --dataset sift_128 --config configs/scalability_validation.json --run-id sift_validation --download --resume
python scripts/audit_results.py --suite results/suites/sift_validation
python scripts/visualize_results.py --suite results/suites/sift_validation
```

[Dataset inventory and formats](docs/DATA_STATUS.md) · [Resolved defaults](configs/scalability.json)

The full protocol uses 100k, 250k, 500k, and 1M indexed vectors per family, with Cohere capped at 600k. It uses 100 fixed held-out queries and three timed repetitions at every size within each family. Use the full defaults with `--stage run` and a fresh run ID, or select **Run all** in the [Colab CPU notebook](notebooks/filtered_search_colab.ipynb). [Reproduction and resume](docs/REPRODUCIBILITY.md)

For a four-method comparison at one size with your own categories or predicate mask, use [search_custom_data.py](scripts/search_custom_data.py).

## Study materials

| Resource | Contents |
| --- | --- |
| [System design](docs/SYSTEM_DESIGN.md) | Block pruning architecture and software components |
| [Experimental protocol](docs/EXPERIMENTS.md) | Controlled variables, timing boundaries and metric definitions |
| [Algorithm and metric formulas](docs/FORMULAS.md) | Filtered ranking, pruning, latency, quality and work calculations |
| [Measurements](docs/RESULTS.md) | Evaluation coverage, four-method tables, SVG figures and correctness audit |
| [Attribution](docs/ATTRIBUTION.md) | Related work, dataset provenance and software credits |
| [Search implementation](src/pabp/categorical_blocks.py) | Categorical summary construction and PABP query processing |
