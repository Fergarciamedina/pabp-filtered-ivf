"""Search local vectors by category and write one JSON record per query."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .index import PABPIndex


def read_parquet(path: Path, columns: list[str]):
    from pyarrow import parquet

    table = parquet.read_table(path, columns=list(dict.fromkeys(columns)))
    if any(name not in table.column_names for name in columns):
        raise ValueError(f"{path} must contain columns {columns}")
    if any(table[name].null_count for name in columns):
        raise ValueError(f"{path} contains nulls in columns {columns}")
    return table


def parquet_vectors(path: Path, table, column: str) -> np.ndarray:
    from pyarrow import types

    values = table[column].combine_chunks()
    if types.is_fixed_size_list(values.type):
        width = values.type.list_size
    elif types.is_list(values.type) or types.is_large_list(values.type):
        lengths = values.value_lengths().to_numpy()
        if not len(lengths) or not np.all(lengths == lengths[0]):
            raise ValueError(f"{path} column {column} must contain equal-length vectors")
        width = int(lengths[0])
    else:
        raise ValueError(f"{path} column {column} must be a list of vector coordinates")
    coordinates = values.flatten()
    if coordinates.null_count:
        raise ValueError(f"{path} column {column} contains null vector coordinates")
    return coordinates.to_numpy().reshape(len(values), width)


def categories_from_csv(path: Path, category_column: str, id_column: str | None):
    categories = []
    ids = [] if id_column else None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = [category_column, id_column] if id_column else [category_column]
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain columns {columns}")
        for row in reader:
            categories.append(row[category_column])
            if ids is not None:
                ids.append(row[id_column])
    return categories, ids


def jsonl_records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} must contain a JSON object")
            yield row


def jsonl_column(path: Path, records, field: str):
    try:
        return [row[field] for row in records]
    except KeyError as exc:
        raise ValueError(f"{path} is missing the field {field!r}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Base vectors in .npy, .parquet or .jsonl")
    parser.add_argument("--queries", type=Path, required=True, help="One or more queries in .npy, .parquet or .jsonl")
    parser.add_argument("--metadata", type=Path, help="CSV with one row per .npy base vector, in the same order")
    parser.add_argument("--vector-column", default="embedding", help="Base embedding column or field")
    parser.add_argument("--query-column", default="embedding", help="Query embedding column or field")
    parser.add_argument("--category-column", default="category")
    parser.add_argument("--id-column", help="Optional unique external identifier in base records or metadata CSV")
    parser.add_argument("--allowed", nargs="+", required=True, help="Allowed category values")
    parser.add_argument("--metric", choices=["l2", "ip"], default="l2")
    parser.add_argument("--nlist", type=int)
    parser.add_argument("--nprobe", type=int)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, help="New JSON Lines file. Defaults to standard output.")
    args = parser.parse_args()
    try:
        if args.metadata and args.data.suffix.lower() != ".npy":
            raise ValueError("Provide the category field inside the base records")
        if args.data.suffix.lower() == ".npy":
            if not args.metadata or args.metadata.suffix.lower() != ".csv":
                raise ValueError(".npy base vectors require --metadata pointing to a row-aligned CSV")
            vectors = np.load(args.data, mmap_mode="r", allow_pickle=False)
            categories, ids = categories_from_csv(args.metadata, args.category_column, args.id_column)
        elif args.data.suffix.lower() == ".parquet":
            columns = [args.vector_column, args.category_column]
            if args.id_column:
                columns.append(args.id_column)
            table = read_parquet(args.data, columns)
            vectors = parquet_vectors(args.data, table, args.vector_column)
            categories = table[args.category_column].to_pylist()
            ids = table[args.id_column].to_pylist() if args.id_column else None
        elif args.data.suffix.lower() == ".jsonl":
            rows = list(jsonl_records(args.data))
            vectors = jsonl_column(args.data, rows, args.vector_column)
            categories = jsonl_column(args.data, rows, args.category_column)
            ids = jsonl_column(args.data, rows, args.id_column) if args.id_column else None
        else:
            raise ValueError("Base file format must be .npy, .parquet or .jsonl")

        if args.queries.suffix.lower() == ".npy":
            queries = np.load(args.queries, mmap_mode="r", allow_pickle=False)
        elif args.queries.suffix.lower() == ".parquet":
            table = read_parquet(args.queries, [args.query_column])
            queries = parquet_vectors(args.queries, table, args.query_column)
        elif args.queries.suffix.lower() == ".jsonl":
            queries = jsonl_column(args.queries, jsonl_records(args.queries), args.query_column)
        else:
            raise ValueError("Query file format must be .npy, .parquet or .jsonl")
        if any(type(value) not in (int, str) or value == "" for value in categories):
            raise ValueError("Provide one nonempty text or integer category per base vector")

        index = PABPIndex(vectors, [str(value) for value in categories], ids=ids, nlist=args.nlist,
                          block_size=args.block_size, metric=args.metric)
        results = index.search(queries, args.allowed, k=args.k, nprobe=args.nprobe)
        records = []
        for query_id, result in enumerate(results):
            record = {"query_index": query_id, "metric": args.metric, **asdict(result)}
            if result.external_ids is None:
                del record["external_ids"]
            records.append(json.dumps(record, allow_nan=False))
        content = "\n".join(records) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(content)
        else:
            sys.stdout.write(content)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
