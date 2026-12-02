"""Export reference comparisons and SVG figures from an indexed-count campaign."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 10, 'svg.hashsalt': 'pabp'})

METHODS = {
    'exact_prefilter': ('B1 Exact', '#6a4c93'),
    'ivf_postfilter': ('B2 Post-filter', '#d97706'),
    'faiss_bitmap': ('B3 Bitmap', '#167a91'),
    'pabp': ('B4 PABP', '#bd3155'),
}
DATASETS = {
    'sift_128': 'SIFT', 'gist_960': 'GIST', 'deep_96': 'Deep',
    'glove_100': 'GloVe', 'cohere_wikipedia': 'Cohere Wikipedia', 'local': 'Local dataset',
}
MEASURES = (
    ('mean_recall_at_10', 'Filtered Recall@10', 'recall', False),
    ('mean_completeness', 'Completeness', 'completeness', False),
    ('p50_latency_ms', 'Median query latency (ms)', 'p50_latency', True),
    ('p95_latency_ms', '95th percentile query latency (ms)', 'p95_latency', True),
    ('qps_sequential', 'Sequential queries per second', 'qps', True),
)


def save_figure(fig, output: Path) -> None:
    fig.savefig(output, bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)
    output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines()) + '\n')


def plot_selectivity(index, count, families, selectivities, distribution, output):
    for metric, label, filename, log in MEASURES:
        fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
        for ax, dataset in zip(grid.flat, families):
            for method, (name, color) in METHODS.items():
                values = [float(index[(count, dataset, distribution, s, method)][metric]) for s in selectivities]
                ax.plot([100 * s for s in selectivities], values, marker='o', color=color, label=name)
            ax.set_title(DATASETS[dataset])
            ax.set_xlabel('Selectivity (%)')
            ax.set_xscale('log')
            ax.set_xticks([100 * s for s in selectivities], [f'{100 * s:g}' for s in selectivities])
            ax.grid(alpha=.2)
            if log:
                ax.set_yscale('log')
            else:
                ax.set_ylim(-.03, 1.05)
        for ax in list(grid.flat)[len(families):]:
            ax.set_axis_off()
        grid[1, 2].legend(*grid[0, 0].get_legend_handles_labels(), loc='center', frameon=False)
        fig.suptitle(f'{count:,} indexed vectors · {distribution} metadata')
        fig.supylabel(label)
        save_figure(fig, output / f'n{count}_{filename}_by_selectivity_{distribution}.svg')

    fig, grid = plt.subplots(2, 2, figsize=(7.8, 6.1), sharex=True, sharey=True, layout='constrained')
    for ax, (method, (title, _)) in zip(grid.flat, METHODS.items()):
        for dataset in families:
            rows = [index[(count, dataset, distribution, s, method)] for s in selectivities]
            ax.plot([float(row['mean_recall_at_10']) for row in rows],
                    [float(row['p50_latency_ms']) for row in rows], marker='o',
                    color=plt.get_cmap('tab10').colors[list(DATASETS).index(dataset)], label=DATASETS[dataset])
        ax.set_title(title)
        ax.set_yscale('log')
        ax.set_xlim(-.03, 1.05)
        ax.grid(alpha=.2)
    grid[0, 0].legend(loc='best', fontsize=7)
    fig.suptitle(f'{count:,} indexed vectors · {distribution} metadata')
    fig.supxlabel('Filtered Recall@10')
    fig.supylabel('Median query latency (ms)')
    save_figure(fig, output / f'n{count}_method_tradeoffs_{distribution}.svg')


def plot_scaling(rows, distribution, selectivity, output):
    if len({(r['queries'], r['repetitions'], r['warmup_queries']) for r in rows}) != 1:
        raise ValueError('Scaling curves require a common query count, repetition count and warmup')
    query_hashes = defaultdict(set)
    for row in rows:
        query_hashes[row['dataset']].add(row['queries_sha256'])
    if any(len(hashes) != 1 for hashes in query_hashes.values()):
        raise ValueError('Query inputs changed across sizes')

    for metric, label, filename, log in MEASURES:
        fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
        lines = {}
        split_hosts = False
        families = [dataset for dataset in DATASETS if any(row['dataset'] == dataset for row in rows)]
        for ax, dataset in zip(grid.flat, families):
            ax.set_title(DATASETS[dataset])
            ax.set_xlabel('Indexed vectors (thousands)')
            ax.grid(alpha=.2)
            if log:
                ax.set_yscale('log')
            else:
                ax.set_ylim(-.03, 1.05)
            for method, (name, color) in METHODS.items():
                groups = defaultdict(list)
                for row in rows:
                    if (row['dataset'], row['method']) == (dataset, method):
                        host = (row['runtime_cpu'], row['runtime_platform']) if log else ()
                        groups[host].append((int(row['vector_count']), float(row[metric])))
                for group in groups.values():
                    x, y = zip(*sorted(group))
                    line, = ax.plot([n / 1000 for n in x], y, marker='o', color=color, label=name)
                    lines[method] = line
                split_hosts |= len(groups) > 1
        for ax in list(grid.flat)[len(families):]:
            ax.set_axis_off()
        grid[1, 2].legend(lines.values(), [METHODS[m][0] for m in lines], loc='center', frameon=False,
                          title='Separate curves by host' if split_hosts else None)
        fig.suptitle(f'{distribution.capitalize()} metadata · {100 * selectivity:g}% selectivity')
        fig.supylabel(label)
        save_figure(fig, output / f'{filename}_by_n_{distribution}_s{round(selectivity * 10000):04d}.svg')


def plot_pabp_pruning(index, counts, families, selectivities, distribution, output):
    fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
    for ax, dataset in zip(grid.flat, families):
        for count in counts:
            values = [float(index[(count, dataset, distribution, s, 'pabp')]['block_skip_fraction'] or 0)
                      for s in selectivities]
            ax.plot([100 * s for s in selectivities], values, marker='o', label=f'{count // 1000}k')
        ax.set_title(DATASETS[dataset])
        ax.set_xlabel('Selectivity (%)')
        ax.set_xscale('log')
        ax.set_xticks([100 * s for s in selectivities], [f'{100 * s:g}' for s in selectivities])
        ax.set_ylim(-.03, 1.05)
        ax.grid(alpha=.2)
    for ax in list(grid.flat)[len(families):]:
        ax.set_axis_off()
    grid[0, 0].legend(loc='best', frameon=False, title='Indexed vectors')
    fig.suptitle(f'PABP block pruning · {distribution} metadata')
    fig.supylabel('Fraction of visited blocks skipped')
    save_figure(fig, output / f'pabp_block_skip_fraction_by_selectivity_{distribution}.svg')


def plot_setup_costs(rows, families, output):
    counts = sorted({int(row['vector_count']) for row in rows})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['dataset'], int(row['vector_count']))].append(row)
    fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), layout='constrained')
    for ax, dataset in zip(grid.flat, families):
        for column, label, color in (
            ('build_seconds', 'Shared IVF build', '#167a91'),
            ('pabp_build_seconds', 'PABP summaries', '#bd3155'),
            ('bitmap_build_seconds', 'Bitmap preparation', '#d97706'),
        ):
            values = []
            for count in counts:
                observations = [float(row[column]) for row in grouped[(dataset, count)] if row.get(column)]
                values.append(sum(observations) / len(observations) if observations else 0)
            ax.plot([n / 1000 for n in counts], values, marker='o', label=label, color=color)
        ax.set_title(DATASETS[dataset])
        ax.set_xlabel('Indexed vectors (thousands)')
        ax.set_yscale('log')
        ax.grid(alpha=.2)
    for ax in list(grid.flat)[len(families):]:
        ax.set_axis_off()
    grid[0, 0].legend(fontsize=7)
    fig.supylabel('Build time (seconds)')
    fig.suptitle('Index and filter-structure build costs')
    save_figure(fig, output / 'build_time_components_by_n.svg')

    fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), layout='constrained')
    for ax, dataset in zip(grid.flat, families):
        for column, label, color in (
            ('faiss_serialized_bytes', 'Shared IVF serialized size', '#167a91'),
            ('bitmap_bytes', 'Bitmap payload', '#d97706'),
            ('pabp_summary_bytes', 'PABP summaries', '#bd3155'),
        ):
            values = []
            for count in counts:
                observations = [float(row[column]) for row in grouped[(dataset, count)] if row.get(column)]
                values.append(sum(observations) / len(observations) if observations else 0)
            ax.plot([n / 1000 for n in counts], [max(value, 1) / 1e6 for value in values],
                    marker='o', label=label, color=color)
        ax.set_title(DATASETS[dataset])
        ax.set_xlabel('Indexed vectors (thousands)')
        ax.set_yscale('log')
        ax.grid(alpha=.2)
    for ax in list(grid.flat)[len(families):]:
        ax.set_axis_off()
    grid[0, 0].legend(fontsize=7)
    fig.supylabel('Structure payload (MB)')
    fig.suptitle('Memory payloads by shared and method-specific structures')
    save_figure(fig, output / 'memory_structure_payloads_by_n.svg')


def write_figure_index(root: Path) -> None:
    labels = {
        'random': 'Random metadata figures',
        'correlated': 'Vector-correlated metadata figures',
        'shared': 'Build and memory figures shared across distributions',
    }
    links = []
    for group, title in labels.items():
        folder = root / group
        if not folder.is_dir():
            continue
        files = sorted(folder.glob('*.svg'))
        if not files:
            continue
        doc_name = f'{group.upper()}_FIGURES.md'
        entries = '\n'.join(f'- [{path.stem}]({group}/{path.name})' for path in files)
        (root / doc_name).write_text(f'# {title}\n\n{entries}\n', encoding='utf-8')
        links.append(f'- [{title}]({doc_name}) — {len(files)} figures')
    (root / 'FIGURE_INDEX.md').write_text(
        '# Comparison figures\n\nFigures are grouped by metadata workload.\n\n'
        + '\n'.join(links) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Defaults to <suite>/comparison')
    parser.add_argument('--distribution', choices=('random', 'correlated', 'both'), default='both',
                        help='Metadata workload to plot; both writes separate distribution folders')
    parser.add_argument('--selectivity', type=float, default=.01, help='Selectivity for the scaling figures')
    args = parser.parse_args()
    plan = json.loads((args.suite / 'plan.json').read_text())
    settings = plan['settings']
    selectivities = sorted(set(settings['selectivities']), reverse=True)
    distributions = settings['distributions'] if args.distribution == 'both' else [args.distribution]
    if any(distribution not in settings['distributions'] for distribution in distributions) or args.selectivity not in selectivities:
        parser.error('Choose a distribution and selectivity present in the plan')
    anchor = {'nlist': settings['nlist'], **settings['anchor']}
    with (args.suite / 'suite_summary.csv').open(newline='', encoding='utf-8') as source:
        rows = [r for r in csv.DictReader(source) if all(int(r[k]) == v for k, v in anchor.items())]
    index = {(int(r['vector_count']), r['dataset'], r['distribution'], float(r['selectivity']), r['method']): r
             for r in rows}
    workloads = {(w['base_count'], w['dataset']) for w in plan['workloads']}
    expected = {(count, dataset, distribution, s, method)
                for count, dataset in workloads for distribution in settings['distributions']
                for s in selectivities for method in METHODS}
    if not rows or len(rows) != len(index) or set(index) != expected:
        raise ValueError('Expected all four methods and all reference predicates for each planned indexed count')
    output = args.output or args.suite / 'comparison'
    figure_root = output / 'figures'
    shared_figures = figure_root / 'shared'
    shared_figures.mkdir(parents=True, exist_ok=True)
    families = [name for name in DATASETS if any(dataset == name for _, dataset in workloads)]
    counts = sorted({n for n, _ in workloads})
    plot_setup_costs(rows, families, shared_figures)
    for distribution in distributions:
        figures = figure_root / distribution
        figures.mkdir(parents=True, exist_ok=True)
        for count in sorted({n for n, _ in workloads}):
            count_families = [name for name in DATASETS if (count, name) in workloads]
            plot_selectivity(index, count, count_families, selectivities, distribution, figures)
        plot_pabp_pruning(index, counts, families, selectivities, distribution, figures)
        scaling = [row for key, row in index.items() if key[2:4] == (distribution, args.selectivity)]
        plot_scaling(scaling, distribution, args.selectivity, figures)
    write_figure_index(figure_root)
    table = output / 'reference_comparison.csv'
    with table.open('w', newline='', encoding='utf-8') as handle:
        fields = [name for name in rows[0] if name != 'case']
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(index[key] for key in sorted(index))
    print(f'Created distribution-grouped SVG comparisons and {table} from {len(rows)} reference measurements.')


if __name__ == '__main__':
    main()
