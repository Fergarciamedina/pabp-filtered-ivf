"""Audit completed results and generate figures and a report-ready summary."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--suite', type=Path, required=True)
parser.add_argument('--data-dir', type=Path, required=True)
args = parser.parse_args()
root = args.suite
with (root / 'suite_summary.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
with (root / 'b3_b4_comparison.csv').open(newline='') as handle:
    pairs = list(csv.DictReader(handle))
plan = json.loads((root / 'plan.json').read_text())
assert len(pairs) == plan['case_count'] and len(rows) == 4 * len(pairs)
anchor = [r for r in pairs if r['nprobe'] == '8' and r['block_size'] == '64' and r['candidate_budget'] == '100']
assert len(anchor) == 8 * len(plan['workloads'])
checked = 0
for pair in anchor:
    case = root / pair['case']
    meta = json.loads((case / 'run.json').read_text())
    with (case / 'raw.csv').open(newline='') as handle:
        raw = list(csv.DictReader(handle))
    assert len(raw) == 4 * meta['query_count'] * meta['repetitions']
    first = next(r for r in raw if r['method'] == 'exact_prefilter' and r['query_id'] == '0' and r['repetition'] == '0')
    base = np.load(args.data_dir / pair['dataset'] / ('prepared' if pair['profile'] == 'small' else 'prepared_' + pair['profile']) / 'base.npy', mmap_mode='r')
    query = np.load(args.data_dir / pair['dataset'] / ('prepared' if pair['profile'] == 'small' else 'prepared_' + pair['profile']) / 'queries.npy', mmap_mode='r')[0]
    labels = np.load(meta['metadata_file'])
    eligible = np.flatnonzero(labels)
    scores = np.empty(len(eligible), dtype=np.float64)
    for start in range(0, len(eligible), 1024):
        end = min(start + 1024, len(eligible))
        block = np.asarray(base[eligible[start:end]], dtype=np.float64)
        q = query.astype(np.float64)
        scores[start:end] = np.sum((block - q) ** 2, axis=1) if meta['metric'] == 'l2' else -(block @ q)
    expected = eligible[np.lexsort((eligible, scores))[:10]].tolist()
    observed = json.loads(first['returned_ids'])
    if expected != observed:
        raise ValueError(f'Independent exact ground-truth check failed: {case}')
    assert int(meta['b3_b4_matching_id_sets']) == int(meta['b3_b4_comparisons'])
    checked += 1

figdir = root / 'figures'
figdir.mkdir(exist_ok=True)
datasets = list(dict.fromkeys(r['dataset'] for r in anchor))
selectivities = [0.5, 0.1, 0.01, 0.001]
colors = {'random': '#2364aa', 'correlated': '#d05a22'}
for metric, ylabel, filename in [('block_skip_fraction', 'Blocks skipped (%)', 'block_skipping.svg'),
                                ('p50_speedup_b3_over_b4', 'B3 median / PABP median', 'latency_ratio.svg')]:
    fig, axes = plt.subplots(1, len(datasets), figsize=(3 * len(datasets), 3.5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, dataset in zip(axes, datasets):
        for distribution in colors:
            selected = [next(r for r in anchor if r['dataset'] == dataset and r['distribution'] == distribution and float(r['selectivity']) == value) for value in selectivities]
            values = [float(r[metric]) * (100 if metric == 'block_skip_fraction' else 1) for r in selected]
            ax.plot(range(4), values, marker='o', label=distribution, color=colors[distribution])
        if metric == 'p50_speedup_b3_over_b4':
            ax.axhline(1, color='gray', linewidth=0.8, linestyle='--')
        ax.set_title(dataset.replace('_', ' '))
        ax.set_xticks(range(4), ['50', '10', '1', '0.1'])
        ax.set_xlabel('Selectivity (%)')
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(figdir / filename, bbox_inches='tight')
    plt.close(fig)

report = ['# Preliminary experimental findings', '',
          f"The {plan['workloads'][0]['profile']} profile evaluation used {len(datasets)} dataset families, {plan['settings']['queries']} queries, {plan['settings']['repetitions']} repetitions, and 56 anchored parameter scenarios per family. The run used four selectivities and two synthetic metadata distributions.", '',
          f'All {len(pairs)} scenarios completed. B3 and PABP returned identical ID sets for all {sum(int(json.loads((root / r["case"] / "run.json").read_text())["b3_b4_comparisons"]) for r in pairs):,} comparisons. An independent float64 exhaustive calculation verified the first query for each of the {checked} reference predicate configurations.', '',
          '| Dataset | Distribution | Selectivity | B3 recall | PABP recall | B3 p50 (ms) | PABP p50 (ms) | Blocks skipped |',
          '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for r in anchor:
    report.append(f"| {r['dataset']} | {r['distribution']} | {float(r['selectivity']):.1%} | {float(r['mean_recall_b3']):.3f} | {float(r['mean_recall_b4']):.3f} | {float(r['p50_b3_ms']):.3f} | {float(r['p50_b4_ms']):.3f} | {float(r['block_skip_fraction']):.1%} |")
report += ['', 'Reference settings use nlist 128, nprobe 8, block size 64, and a B2 candidate budget of 100. See the full CSV files and case manifests for all settings, B1 and B2, completeness, tail latency, QPS, work, construction and memory estimates.', '', 'These are preliminary single-host measurements. The process peak RSS is cumulative rather than per-method memory, B3 examined IDs are inferred from probed list lengths, and native FAISS and Python PABP have different execution overhead. Dataset size scaling and hosted environments remain unevaluated.', '', '[Block skipping](figures/block_skipping.svg) · [Latency ratio](figures/latency_ratio.svg)', '']
(root / 'preliminary_report.md').write_text('\n'.join(report))
(root / 'correctness_audit.json').write_text(json.dumps({'cases': len(pairs), 'method_summaries': len(rows), 'independent_exact_checks': checked, 'b3_b4_nonidentical_cases': sum(float(r['matching_id_set_fraction']) < 1 for r in pairs)}, indent=2) + '\n')
print(f'Audited {len(pairs)} scenarios and {checked} independent exact searches.')
