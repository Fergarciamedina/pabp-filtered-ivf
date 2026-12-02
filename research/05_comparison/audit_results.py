"""Recompute recall, completeness, and B3–B4 agreement from per-query results."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path


def audit_suite(root: Path) -> dict:
    with (root / 'suite_summary.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    with (root / 'b3_b4_comparison.csv').open(newline='') as handle:
        pairs = list(csv.DictReader(handle))
    plan = json.loads((root / 'plan.json').read_text())
    assert len(pairs) == plan['case_count'] and len(rows) == 4 * len(pairs)
    exact_predicates = set()
    raw_checks = 0
    paired_checks = 0
    identical_pairs = 0
    summaries = {(row['case'], row['method']): row for row in rows}
    for pair in pairs:
        case = root / pair['case']
        meta = json.loads((case / 'run.json').read_text())
        assert meta['code_sha256'] == plan['code_sha256'], case
        assert meta['exact_float64_first_query_checked'], case
        exact_predicates.add((meta['dataset'], meta['vector_count'], meta['distribution'], meta['selectivity']))
        groups = defaultdict(dict)
        with (case / 'raw.csv').open(newline='') as handle:
            for row in csv.DictReader(handle):
                group = groups[(row['query_id'], row['repetition'])]
                assert row['method'] not in group, case
                group[row['method']] = row
        assert len(groups) == meta['query_count'] * meta['repetitions'], case
        with (case / 'knn_reference.csv').open(newline='') as handle:
            reference_rows = {row['query_id']: row for row in csv.DictReader(handle)}
        assert len(reference_rows) == meta['query_count'], case
        target = min(10, meta['eligible_count'])
        recomputed = defaultdict(list)
        identical = 0
        for group in groups.values():
            assert set(group) == {'exact_prefilter', 'ivf_postfilter', 'faiss_bitmap', 'pabp'}, case
            bitmap_ids = set(json.loads(group['faiss_bitmap']['returned_ids']))
            pabp_ids = set(json.loads(group['pabp']['returned_ids']))
            identical += bitmap_ids == pabp_ids
            reference = reference_rows[next(iter(group.values()))['query_id']]
            truth = set(json.loads(reference['returned_ids']))
            assert int(reference['ids_examined']) == meta['vector_count'], case
            assert set(json.loads(group['exact_prefilter']['returned_ids'])) == truth, case
            assert len(truth) == target, case
            for row in group.values():
                ids = json.loads(row['returned_ids'])
                assert len(ids) == len(set(ids)) and len(ids) <= target, case
                recall = len(truth.intersection(ids)) / target if target else 1
                completeness = len(ids) / target if target else 1
                assert isclose(float(row['recall_at_10']), recall, abs_tol=1e-12), case
                assert isclose(float(row['completeness']), completeness, abs_tol=1e-12), case
                recomputed[row['method']].append((recall, completeness))
                raw_checks += 1
        assert identical == meta['b3_b4_matching_id_sets'], case
        assert int(meta.get('b3_b4_equivalent_scores', identical)) == len(groups) == meta['b3_b4_comparisons'], case
        paired_checks += len(groups)
        identical_pairs += identical
        for method, values in recomputed.items():
            summary = summaries[(pair['case'], method)]
            for metric, observations in zip(('mean_recall_at_10', 'mean_completeness'), zip(*values)):
                assert isclose(float(summary[metric]), sum(observations) / len(values), abs_tol=1e-12), case

    return {
        'cases': len(pairs), 'method_summaries': len(rows),
        'recall_completeness_rows_checked': raw_checks,
        'b3_b4_pairs_checked': paired_checks, 'b3_b4_identical_id_sets': identical_pairs,
        'independent_float64_first_query_checks_during_run': len(exact_predicates),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True, help='Completed suite directory')
    args = parser.parse_args()
    result = audit_suite(args.suite)
    (args.suite / 'correctness_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"Audited {result['cases']} scenarios and recomputed "
          f"{result['recall_completeness_rows_checked']:,} recall and completeness rows.")


if __name__ == '__main__':
    main()
