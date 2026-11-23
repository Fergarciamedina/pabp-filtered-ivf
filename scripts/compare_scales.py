"""Combine measured suite summaries and chart the reference settings across sizes."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'svg.fonttype': 'none'})

parser = argparse.ArgumentParser()
parser.add_argument('--suites', type=Path, nargs='+', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
rows = []
for suite in args.suites:
    with (suite / 'suite_summary.csv').open(newline='') as handle:
        rows.extend(csv.DictReader(handle))
args.output.mkdir(parents=True, exist_ok=True)
with (args.output / 'all_summaries.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
axes = list(grid.flat)
for ax, dataset in zip(axes, ['sift_128', 'gist_960', 'deep_96', 'glove_100', 'cohere_wikipedia']):
    for method, color in [('faiss_bitmap', '#2364aa'), ('pabp', '#d05a22')]:
        selected = [r for r in rows if r['dataset'] == dataset and r['method'] == method
                    and r['distribution'] == 'random' and float(r['selectivity']) == 0.01
                    and r['nprobe'] == '8' and r['block_size'] == '64' and r['candidate_budget'] == '100']
        selected.sort(key=lambda r: int(r['vector_count']))
        ax.plot([int(r['vector_count']) for r in selected], [float(r['p50_latency_ms']) for r in selected],
                marker='o', label=method, color=color)
    ax.set_title(dataset.replace('_', ' '))
    ax.set_xlabel('Indexed vectors')
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.grid(alpha=.2)
axes[-1].set_axis_off()
axes[-1].legend(*axes[0].get_legend_handles_labels(), loc='center', frameon=False)
fig.supylabel('Median query latency (ms)')
fig.savefig(args.output / 'scaling_latency.svg', bbox_inches='tight')
