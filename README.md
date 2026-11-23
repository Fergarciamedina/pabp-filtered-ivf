# Predicate-Aware Block Pruning for Filtered IVF Search

PABP searches for nearby vectors that match a category filter. It builds summaries for blocks of IVF rows, then uses those summaries to skip blocks that contain no allowed category.

## Use PABP with your data

Use Python 3.11. From the repository root, install the library with `python -m pip install -e .`. For Parquet input, install with `python -m pip install -e '.[parquet]'`.

```python
from pabp import PABPIndex

# records come from your database or file reader. Field names come from your schema.
index = PABPIndex.from_records(
    records, vector_field=vector_field, category_field=category_field, id_field=id_field
)
hits, = index.search(query_vector, [category_to_match], k=10)
print(hits.external_ids, hits.scores)
```

If you already have matrices and a category array, call `PABPIndex(vectors, categories, ids=ids)`. For a file on disk, run the installed command and pass the field names and allowed value from your dataset or application.

```bash
pabp-query --data "$DATA_FILE" --queries "$QUERY_FILE" \
  --vector-column "$VECTOR_FIELD" --category-column "$CATEGORY_FIELD" \
  --id-column "$ID_FIELD" --allowed "$CATEGORY_VALUE" --k 10
```

The command accepts Parquet, JSON Lines and NumPy with CSV metadata. It returns one JSON object per query with ranked row IDs, scores and any original IDs you supplied. [Input assumptions, database examples and output fields](docs/USAGE.md)

## Reproduce the research

Install the experiment dependencies with `python -m pip install -r research/requirements.txt`. Run these commands from the repository root.

```bash
python research/run_scalability.py --stage run --dataset sift_128 \
  --config research/configs/scalability_validation.json --run-id sift_validation \
  --download --resume
python research/audit_results.py --suite results/suites/sift_validation
python research/visualize_results.py --suite results/suites/sift_validation
```

This example reproduces the SIFT validation. To evaluate your own matrices, supply `--base`, `--queries`, `--metric` and `--sizes`. The investigation compares each method on the same vectors, queries, filter, metric and requested result count. [Research guide](research/README.md) · [Measured results](research/docs/RESULTS.md)
