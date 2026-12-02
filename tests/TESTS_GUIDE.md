# Test guide

Location `tests/` · [Repository overview](../README.md) · [PABP code guide](../src/04_pabp/pabp/CODE_GUIDE.md) · [Execution flow](../research/05_comparison/architecture/EXECUTION_FLOW.md)

## What is here

`test_categorical_blocks.py` is a small `unittest` module for the PABP block-search core. It uses synthetic vectors and a temporary FAISS IVF index; it does not download or read the five benchmark datasets.

| Test | What it checks |
| --- | --- |
| `test_presence_bits_and_partial_block` | Encodes category IDs 0 and 63, checks the 64th bit, verifies a final block shorter than `B`, preserves an empty IVF list and checks the summary byte count. |
| `test_reuses_summaries_for_four_predicates_and_matches_faiss` | Reuses one set of block summaries with four allowed-category predicates. Compares PABP IDs with exact pre-filter results, checks post-filter output against an exact shortlist, compares its ID set with FAISS bitmap search and confirms that queries do not modify the summaries. |

The fixture has 256 synthetic eight-dimensional vectors, four IVF lists, squared L2 distance and a block size of eight. It is deliberately small so the assertions run without benchmark data.

## Run

From the repository root, set up the documented Python 3.11 environment and run the tests with the standard library test runner:

```bash
bash setup.sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests use `numpy`, `faiss-cpu` and the editable project packages installed by `setup.sh`.

## Coverage limits

These tests focus on categorical bitsets and candidate correctness for a small L2 example. They do not exercise HDF5 or Parquet acquisition, dataset preparation, all five benchmark families, campaign resume/export, the public CLI/API end to end, resource limits, or latency and memory measurements. Use the [reproduction guide](../research/05_comparison/REPRODUCTION_GUIDE.md) for campaign execution and the [result audit](../research/05_comparison/audit_results.py) for saved benchmark outputs.
