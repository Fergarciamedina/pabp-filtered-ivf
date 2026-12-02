"""Compare selected filtered search methods on user-provided vectors."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2] / 'src'
for package_root in reversed(sorted(SRC_ROOT.glob('0[0-4]_*'))):
    sys.path.insert(0, str(package_root))
from pabp.categorical_blocks import build_categorical_blocks, category_lookup, search_categorical
from pabp.ivf import build_ivf, list_ids
from exact_prefilter import exact_prefilter
from faiss_bitmap import bitmap_selector, faiss_bitmap
from ivf_postfilter import ivf_postfilter
from runtime_resources import require_memory
from prepare_hdf5 import sha256
from scalability_inputs import metadata_scores, ranked_mask

METHODS = ('exact_prefilter', 'ivf_postfilter', 'faiss_bitmap', 'pabp')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', type=Path, required=True, help='Two-dimensional .npy base vector array')
parser.add_argument('--queries', type=Path, required=True, help='Separate two-dimensional .npy query array')
parser.add_argument('--vectors', type=int, required=True, help='Number of base rows to index')
parser.add_argument('--query-count', type=int, default=20)
parser.add_argument('--metric', choices=('l2', 'ip'), required=True, help='Squared L2 or inner product')
parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
metadata = parser.add_mutually_exclusive_group()
metadata.add_argument('--mask', type=Path, help='Boolean .npy eligibility mask with one value per indexed vector')
metadata.add_argument('--categories', type=Path, help='Integer .npy category column in [0, 63]')
parser.add_argument('--allowed-categories', type=int, nargs='+', help='Accepted category IDs for a categorical predicate')
parser.add_argument('--selectivity', type=float, default=0.1)
parser.add_argument('--distribution', choices=('random', 'correlated'), default='random')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--nlist', type=int, default=128)
parser.add_argument('--nprobe', type=int, default=8)
parser.add_argument('--block-size', type=int, default=64)
parser.add_argument('--candidate-budget', type=int, default=100)
parser.add_argument('--output', type=Path, required=True, help='New directory for measured results')
args = parser.parse_args()
if bool(args.categories) != bool(args.allowed_categories):
    parser.error('--categories and --allowed-categories must be supplied together')
if args.allowed_categories and any(not 0 <= value <= 63 for value in args.allowed_categories):
    parser.error('Allowed category IDs must be in [0, 63]')
if args.output.exists():
    raise FileExistsError(f'Output directory exists: {args.output}')
base_all = np.load(args.base, mmap_mode='r', allow_pickle=False)
query_all = np.load(args.queries, mmap_mode='r', allow_pickle=False)
if (base_all.ndim != 2 or query_all.ndim != 2 or base_all.shape[1] != query_all.shape[1]
        or base_all.dtype != np.float32 or query_all.dtype != np.float32):
    raise ValueError('Base and queries must be float32 matrices with matching dimensions')
if (not 1 <= args.vectors <= len(base_all) or not 1 <= args.query_count <= len(query_all)
        or not 1 <= args.nprobe <= args.nlist <= args.vectors
        or args.block_size < 1 or args.candidate_budget < 1 or args.seed < 0
        or not 0 <= args.selectivity <= 1):
    raise ValueError('Invalid vector count, query count, selectivity, or search parameters')
require_memory(args.vectors, base_all.shape[1])
base = base_all[:args.vectors]
queries = query_all[:args.query_count]
for array in (base, queries):
    for start in range(0, len(array), 4096):
        if not np.isfinite(array[start:start + 4096]).all():
            raise ValueError('Input contains non-finite vectors')
if args.categories:
    column = np.load(args.categories, allow_pickle=False, mmap_mode='r')
    if (column.ndim != 1 or len(column) != len(base_all) or column.dtype.kind not in "iu"
            or column.min() < 0 or column.max() > 63):
        raise ValueError('Categories must have one integer value in [0, 63] per input vector')
    categories = column[:args.vectors].astype(np.uint8)
    allowed = sum(1 << value for value in set(args.allowed_categories))
    labels = category_lookup(allowed)[categories]
elif args.mask:
    labels = np.load(args.mask, allow_pickle=False)
    if labels.dtype != np.bool_ or labels.shape != (len(base),):
        raise ValueError('Mask must have boolean type and exactly one value per indexed vector')
else:
    scores = metadata_scores(base, {args.distribution}, args.seed)[args.distribution]
    labels = ranked_mask(np.argsort(scores, kind="stable"), args.selectivity)
if args.categories is None:
    categories = labels.astype(np.uint8)
    allowed = 1 << 1
eligible = np.flatnonzero(labels)
faiss.omp_set_num_threads(1)
index = build_ivf(base, args.nlist, args.metric, args.seed)
lists = list_ids(index)
bitmap, selector = bitmap_selector(labels)
blocks = build_categorical_blocks(lists, categories, args.block_size)
rows = []
for number, source in enumerate(queries):
    query = np.ascontiguousarray(source)
    # The exact result supplies filtered ground truth for every selected method.
    start = time.perf_counter_ns()
    exact = exact_prefilter(base, query, eligible, 10, args.metric)
    exact_ms = (time.perf_counter_ns() - start) / 1e6
    searches = {
        'ivf_postfilter': lambda: ivf_postfilter(index, query, labels, 10, args.candidate_budget, args.nprobe),
        'faiss_bitmap': lambda: faiss_bitmap(index, query, selector, 10, args.nprobe),
        'pabp': lambda: search_categorical(index, base, query, categories, blocks, allowed, 10, args.nprobe, args.metric),
    }
    for method in dict.fromkeys(args.methods):
        if method == 'exact_prefilter':
            result, elapsed = exact, exact_ms
        else:
            start = time.perf_counter_ns()
            result = searches[method]()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if method == 'faiss_bitmap':
                _, probed = index.quantizer.search(query[None], args.nprobe)
                result.ids_examined = sum(len(lists[i]) for i in probed[0] if i >= 0)
        denominator = min(10, len(eligible))
        rows.append({'query_id': number, 'method': method, 'latency_ms': elapsed,
                     'recall_at_10': len(set(exact.ids) & set(result.ids)) / denominator if denominator else 1.0,
                     'completeness': len(result.ids) / denominator if denominator else 1.0,
                     'ids_examined': result.ids_examined, 'blocks_skipped': result.blocks_skipped,
                     'returned_ids': json.dumps(result.ids), 'exact_ids': json.dumps(exact.ids)})
args.output.mkdir(parents=True)
with (args.output / 'queries.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
manifest.update(base_sha256=sha256(args.base), queries_sha256=sha256(args.queries),
                mask_sha256=sha256(args.mask) if args.mask else None,
                categories_sha256=sha256(args.categories) if args.categories else None,
                pabp_variant='categorical', eligible_count=len(eligible),
                numpy_version=np.__version__, faiss_version=faiss.__version__)
(args.output / 'run.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(args.output)
