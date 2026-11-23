"""Plot measured Recall@10 and latency against the indexed vector count."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

from visualize_results import COLORS, DATASETS, METHODS, plt, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='A size-based suite summary CSV')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(newline='', encoding='utf-8') as source:
        rows = [r for r in csv.DictReader(source) if reference(r)
                and r['distribution'] == 'random' and float(r['selectivity']) == .01]
    if not rows or {r.get('predicate_model') for r in rows} != {'stable_id_ranking_v1'}:
        raise ValueError('Select one size-based campaign with the default reference settings')
    if len({(r['queries'], r['repetitions']) for r in rows}) != 1:
        raise ValueError('Scalability curves require the same query count and repetitions')
    query_hashes = defaultdict(set)
    for row in rows:
        query_hashes[row['dataset']].add(row['queries_sha256'])
    if any(len(hashes) != 1 for hashes in query_hashes.values()):
        raise ValueError('Query sets changed across sizes')
    args.output.mkdir(parents=True, exist_ok=True)
    for key, label, name in (
        ('mean_recall_at_10', 'Filtered Recall@10', 'recall_by_n.svg'),
        ('p50_latency_ms', 'Median query latency (ms)', 'latency_by_n.svg'),
    ):
        fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
        plotted = {}
        split_hosts = False
        for ax, dataset in zip(grid.flat, DATASETS):
            ax.set_title(dataset.replace('_', ' '))
            ax.set_xlabel('Indexed vectors (thousands)')
            ax.grid(alpha=.2, which='both')
            for method in METHODS:
                groups = defaultdict(list)
                for row in rows:
                    if (row['dataset'], row['method']) != (dataset, method):
                        continue
                    host = (row['runtime_cpu'], row['runtime_platform']) if name == 'latency_by_n.svg' else ()
                    groups[host].append((int(row['vector_count']), float(row[key])))
                for group in groups.values():
                    group.sort()
                    if len({n for n, _ in group}) != len(group):
                        raise ValueError(f'Duplicate sizes for {dataset}/{method}')
                    x, y = zip(*group)
                    line, = ax.plot([n / 1000 for n in x], y, marker='o', color=COLORS[method],
                                    label=METHODS[method])
                    plotted[method] = line
                split_hosts |= len(groups) > 1
            if name == 'latency_by_n.svg':
                ax.set_yscale('log')
        grid[1, 2].set_axis_off()
        grid[1, 2].legend(plotted.values(), [METHODS[m] for m in plotted], loc='center', frameon=False,
                          title='Separate curves by host' if split_hosts else None)
        fig.supylabel(label)
        output = args.output / name
        fig.savefig(output, bbox_inches='tight')
        plt.close(fig)
        output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines()) + '\n')


if __name__ == '__main__':
    main()
