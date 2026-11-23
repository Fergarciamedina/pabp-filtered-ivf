"""Audit completed results and generate figures and a report-ready summary."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'svg.fonttype': 'none'})
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--suite', type=Path, required=True)
parser.add_argument('--data-dir', type=Path, help='Optional prepared arrays for an independent float64 audit')
parser.add_argument('--check-only', action='store_true', help='Save audit evidence without plotting')
args = parser.parse_args()
root = args.suite
with (root / 'suite_summary.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
with (root / 'b3_b4_comparison.csv').open(newline='') as handle:
    pairs = list(csv.DictReader(handle))
plan = json.loads((root / 'plan.json').read_text())
assert len(pairs) == plan['case_count'] and len(rows) == 4 * len(pairs)
settings = plan['settings']
anchor = [row for row in pairs if all(int(row[key]) == value for key, value in settings['anchor'].items())]
assert len(anchor) == len(settings['selectivities']) * len(settings['distributions']) * len(plan['workloads'])
raw_checks = 0
paired_checks = 0
identical_pairs = 0
summaries = {(row['case'], row['method']): row for row in rows}
for pair in pairs:
    case = root / pair['case']
    meta = json.loads((case / 'run.json').read_text())
    groups = defaultdict(dict)
    with (case / 'raw.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            group = groups[(row['query_id'], row['repetition'])]
            assert row['method'] not in group, case
            group[row['method']] = row
    assert len(groups) == meta['query_count'] * meta['repetitions'], case
    target = min(10, meta['eligible_count'])
    recomputed = defaultdict(list)
    identical = 0
    for group in groups.values():
        assert set(group) == {'exact_prefilter', 'ivf_postfilter', 'faiss_bitmap', 'pabp'}, case
        bitmap_ids = set(json.loads(group['faiss_bitmap']['returned_ids']))
        pabp_ids = set(json.loads(group['pabp']['returned_ids']))
        identical += bitmap_ids == pabp_ids
        truth = set(json.loads(group['exact_prefilter']['returned_ids']))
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
checked = 0
for pair in anchor:
    case = root / pair['case']
    meta = json.loads((case / 'run.json').read_text())
    with (case / 'raw.csv').open(newline='') as handle:
        raw = list(csv.DictReader(handle))
    assert len(raw) == 4 * meta['query_count'] * meta['repetitions']
    if args.data_dir is not None:
        first = next(r for r in raw if r['method'] == 'exact_prefilter' and r['query_id'] == '0' and r['repetition'] == '0')
        folder = args.data_dir / pair['dataset'] / ('prepared' if pair['profile'] == 'small' else 'prepared_' + pair['profile'])
        base = np.load(folder / 'base.npy', mmap_mode='r')[:int(pair['vector_count'])]
        query = np.load(folder / 'queries.npy', mmap_mode='r')[0]
        mask = Path(meta['metadata_file'])
        if not mask.is_file():
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
            from pabp.search import make_labels
            labels = make_labels(base, float(pair['selectivity']), pair['distribution'], meta['seed'])
        else:
            labels = np.load(mask)
        eligible = np.flatnonzero(labels)
        scores = np.empty(len(eligible), dtype=np.float64)
        for start in range(0, len(eligible), 1024):
            end = min(start + 1024, len(eligible))
            block = np.asarray(base[eligible[start:end]], dtype=np.float64)
            q = query.astype(np.float64)
            scores[start:end] = np.sum((block - q) ** 2, axis=1) if meta['metric'] == 'l2' else -(block @ q)
        expected = np.sort(scores)[:10]
        observed = np.asarray(json.loads(first['returned_ids']), dtype=np.int64)
        actual = np.sort(scores[np.searchsorted(eligible, observed)])
        if len(actual) != len(expected) or not np.allclose(expected, actual, rtol=1e-5, atol=1e-6):
            raise ValueError(f'Independent exact ground-truth check failed: {case}')
        checked += 1

audit = {
    'cases': len(pairs), 'method_summaries': len(rows), 'independent_exact_checks': checked,
    'recall_completeness_rows_checked': raw_checks,
    'b3_b4_pairs_checked': paired_checks, 'b3_b4_identical_id_sets': identical_pairs,
    'b3_b4_nonidentical_cases': sum(float(r['matching_id_set_fraction']) < 1 for r in pairs),
}
(root / 'correctness_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
if args.check_only:
    print(f'Audited {len(pairs)} scenarios and recomputed {raw_checks:,} recall and completeness rows.')
    sys.exit(0)

figdir = root / 'figures'
figdir.mkdir(exist_ok=True)
datasets = list(dict.fromkeys(r['dataset'] for r in anchor))
selectivities = settings['selectivities']
colors = {'random': '#2364aa', 'correlated': '#d05a22'}
for metric, ylabel, filename in [('block_skip_fraction', 'Blocks skipped (%)', 'block_skipping.svg'),
                                ('p50_speedup_b3_over_b4', 'B3 median / PABP median', 'latency_ratio.svg')]:
    fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
    axes = list(grid.flat)
    for ax, dataset in zip(axes, datasets):
        for distribution in colors:
            selected = [next(r for r in anchor if r['dataset'] == dataset and r['distribution'] == distribution and float(r['selectivity']) == value) for value in selectivities]
            values = [float(r[metric]) * (100 if metric == 'block_skip_fraction' else 1) for r in selected]
            ax.plot(range(len(selectivities)), values, marker='o', label=distribution, color=colors[distribution])
        if metric == 'p50_speedup_b3_over_b4':
            ax.axhline(1, color='gray', linewidth=0.8, linestyle='--')
        ax.set_title(dataset.replace('_', ' '))
        ax.set_xticks(range(len(selectivities)), [f'{100 * value:g}' for value in selectivities])
        ax.set_xlabel('Selectivity (%)')
        ax.grid(alpha=0.2)
    for ax in axes[len(datasets):]:
        ax.set_axis_off()
    axes[-1].legend(*axes[0].get_legend_handles_labels(), loc='center', frameon=False)
    fig.supylabel(ylabel)
    fig.savefig(figdir / filename, bbox_inches='tight')
    plt.close(fig)

report = ['# Preliminary experimental findings', '',
          f"The {plan['workloads'][0]['profile']} profile evaluation used {len(datasets)} dataset families, {plan['settings']['queries']} queries, {plan['settings']['repetitions']} repetitions, and {plan['workloads'][0]['cases']} parameter scenarios per family. The run used four selectivities and two synthetic metadata distributions.", '',
          f'All {len(pairs)} scenarios completed. B3 and PABP ID-set agreement is recorded for each scenario. Recall and completeness were recomputed independently for {raw_checks:,} measured searches. An independent float64 exhaustive calculation verified the first query for each of the {checked} reference predicate configurations.', '',
          '| Dataset | Distribution | Selectivity | B3 recall | PABP recall | B3 p50 (ms) | PABP p50 (ms) | Blocks skipped |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in anchor:
    report.append(f"| {r['dataset']} | {r['distribution']} | {float(r['selectivity']):.1%} | {float(r['mean_recall_b3']):.3f} | {float(r['mean_recall_b4']):.3f} | {float(r['p50_b3_ms']):.3f} | {float(r['p50_b4_ms']):.3f} | {float(r['block_skip_fraction']):.1%} |")
report += ['', f"Reference settings use nlist {settings['nlist']}, nprobe {settings['anchor']['nprobe']}, "
           f"block size {settings['anchor']['block_size']}, and a B2 candidate budget of {settings['anchor']['candidate_budget']}."
           ' See the full CSV files and case manifests for all settings, B1 and B2, completeness, tail latency, QPS, work, construction and memory estimates.', '', 'These are preliminary single-host measurements. The process peak RSS is cumulative rather than per-method memory, B3 examined IDs are inferred from probed list lengths, and native FAISS and Python PABP have different execution overhead. Dataset size scaling and hosted environments remain unevaluated.', '', '[Block skipping](figures/block_skipping.svg) · [Latency ratio](figures/latency_ratio.svg)', '']
(root / 'preliminary_report.md').write_text('\n'.join(report))
print(f'Audited {len(pairs)} scenarios and {checked} independent exact searches.')
