# Querying your own vectors with PABP

Location `docs/` · [Up to repository root](../../../README.md)

Build an index with `PABPIndex.from_records` if you have database rows, or with `PABPIndex` if you already have arrays. You can call `search` repeatedly on the index with different query vectors and allowed categories.

| Input | Assumptions |
| --- | --- |
| Base embeddings | Every record has a finite, numeric vector of the same dimension. |
| Category field | Choose one existing column or field, such as a product family or document type. Each row has one nonempty text or integer value. The implementation supports up to 64 distinct values. You supply the field name and the values to match. |
| Original IDs | Optional. Supply unique text or integer identifiers if results should refer back to the source. Otherwise PABP returns zero-based row positions. |
| Query | One vector or a batch with the same dimension and embedding representation as the base. |
| Filter | One or more allowed values of the indexed field. Multiple values are combined by OR. |
| Index and metric | Choose `l2` for squared Euclidean distance or `ip` for inner product. To use cosine similarity, normalize the base and query vectors to unit norm before submitting them. |

Read the rows with the database client or file reader you already use and pass the projected fields to PABP. This gives SQL tables, document stores, vector databases and lakehouse tables the same input contract.

| Source | How to pass it to PABP |
| --- | --- |
| Relational table | Select the ID, vector and category fields. Decode vector columns stored as text into numeric arrays. Pass the resulting rows to `from_records`. |
| Document store or vector database | Use the source client to retrieve the embedding and metadata. Project the chosen field into each record and pass the records to `from_records`. |
| Delta table | Use a Delta reader to select the field values from the table snapshot. Pass those records to `from_records` or export that snapshot to Parquet for the CLI. |
| Parquet or JSON Lines | Pass the file path to `pabp-query` and choose the vector, category and optional ID field. |
| NumPy and CSV | Pass the base embedding matrix as `--data` and the category and optional ID columns in a CSV as `--metadata`. Keep the CSV rows in the same order as the vectors. |

For example, if your export uses the fields `vector`, `document_type` and `record_id`, pass those field names and a value from `document_type`.

```bash
pabp-query --data records.jsonl --queries queries.npy --vector-column vector \
  --category-column document_type --id-column record_id --allowed invoice \
  --k 10 --output hits.jsonl
```

A query file can be a NumPy vector or matrix, a Parquet table, or a JSON Lines file with one vector per record. With Parquet or JSON Lines, `--query-column` selects the query field. Get the full list of flags with `pabp-query --help`. Use `--output` to save JSON Lines to a new file.

For each query, the API returns a `QueryResult` with ranked row `ids`, `scores`, optional `external_ids`, `ids_examined` and `blocks_skipped`. The CLI also includes `query_index` and `metric`. Results can contain fewer than `k` rows if the probed lists contain fewer eligible matches. Keep the indexed rows and categories fixed for the lifetime of the index, and rebuild when that snapshot changes.

[Back to the quick start](../../../README.md) · [Research protocol and algorithm blocks](../../RESEARCH_CATALOG.md)
