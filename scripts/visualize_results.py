"""Create comparison figures and tables from published scenario summaries."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})

METHODS = {'exact_prefilter': 'B1 Exact', 'ivf_postfilter': 'B2 Post-filter',
           'faiss_bitmap': 'B3 Bitmap', 'pabp': 'B4 PABP'}
COLORS = {'exact_prefilter': '#6a4c93', 'ivf_postfilter': '#d97706',
          'faiss_bitmap': '#167a91', 'pabp': '#bd3155'}
DATASETS = ('sift_128', 'gist_960', 'deep_96', 'glove_100', 'cohere_wikipedia')
SELECTIVITIES = (0.5, 0.1, 0.01, 0.001)


def reference(row):
    return (int(row['nlist']) == 128 and int(row['nprobe']) == 8
            and int(row['block_size']) == 64 and int(row['candidate_budget']) == 100)


def profile_order(name):
    if name.startswith('n') and name[1:].isdigit():
        return 1, int(name[1:])
    return 0, ('small', 'medium', 'large', 'scale').index(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results_published/measurements.csv'))
    parser.add_argument('--output', type=Path, default=Path('results_published'))
    args = parser.parse_args()
    with args.input.open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    selected = [row for row in rows if reference(row)]
    index = {(row['profile'], row['dataset'], row['distribution'], float(row['selectivity']), row['method']): row
             for row in selected}
    profiles = sorted({row['profile'] for row in selected}, key=profile_order)
    datasets = {profile: [dataset for dataset in DATASETS if any(
        key[:2] == (profile, dataset) for key in index)] for profile in profiles}
    expected = {(profile, dataset, distribution, selectivity, method)
                for profile in profiles for dataset in datasets[profile]
                for distribution in ('random', 'correlated') for selectivity in SELECTIVITIES
                for method in METHODS}
    if not selected or len(selected) != len(index) or set(index) != expected:
        raise ValueError('Expected all four methods and reference predicates for each reported dataset and profile')
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)

    for profile in profiles:
        for measure, ylabel, filename, log in (
            ('p50_latency_ms', 'Median query latency (ms)', 'latency', True),
            ('mean_recall_at_10', 'Filtered Recall@10', 'recall', False),
        ):
            fig, grid = plt.subplots(2, 3, figsize=(9.3, 5.8), sharey=True, layout='constrained')
            axes = list(grid.flat)
            for ax, dataset in zip(axes, datasets[profile]):
                for method, label in METHODS.items():
                    values = [float(index[(profile, dataset, 'random', s, method)][measure]) for s in SELECTIVITIES]
                    ax.plot(range(4), values, color=COLORS[method], marker='o', label=label, linewidth=1.4)
                ax.set_title(dataset.replace('_', ' '))
                ax.set_xticks(range(4), ['50', '10', '1', '0.1'])
                ax.set_xlabel('Selectivity (%)')
                if log:
                    ax.set_yscale('log')
                else:
                    ax.set_ylim(-0.03, 1.05)
                ax.grid(alpha=.2, which='both')
            for ax in axes[len(datasets[profile]):]:
                ax.set_axis_off()
            axes[-1].legend(*axes[0].get_legend_handles_labels(), loc='center', frameon=False)
            fig.supylabel(ylabel)
            fig.savefig(figures / f'{profile}_{filename}_all_methods.svg', bbox_inches='tight')
            plt.close(fig)

    for profile in profiles:
        fig, grid = plt.subplots(2, 2, figsize=(7.8, 6.1), sharex=True, sharey=True, layout='constrained')
        palette = plt.get_cmap('tab10').colors
        for ax, (method, title) in zip(grid.flat, METHODS.items()):
            for dataset in datasets[profile]:
                subset = [index[(profile, dataset, 'random', selectivity, method)]
                          for selectivity in SELECTIVITIES]
                ax.plot([float(row['mean_recall_at_10']) for row in subset],
                        [float(row['p50_latency_ms']) for row in subset], marker='o',
                        color=palette[DATASETS.index(dataset)], label=dataset, linewidth=1)
            ax.set_title(title)
            ax.set_yscale('log')
            ax.set_xlim(-.03, 1.05)
            ax.grid(alpha=.2, which='both')
        grid[0, 0].legend(loc='best', fontsize=7, frameon=True)
        fig.supxlabel('Filtered Recall@10')
        fig.supylabel('Median query latency (ms)')
        fig.savefig(figures / f'{profile}_method_tradeoffs.svg', bbox_inches='tight')
        plt.close(fig)

    table = args.output / 'reference_comparison.csv'
    with table.open('w', newline='', encoding='utf-8') as output:
        fields = ('profile', 'dataset', 'distribution', 'selectivity', 'method', 'vector_count',
                  'queries', 'timed_searches', 'mean_recall_at_10', 'mean_completeness',
                  'p50_latency_ms', 'p95_latency_ms', 'qps_sequential', 'mean_ids_examined',
                  'block_skip_fraction', 'build_seconds', 'pabp_build_seconds', 'peak_rss_bytes',
                  'pabp_variant', 'faiss_serialized_bytes', 'pabp_summary_bytes', 'pabp_category_bytes',
                  'b3_b4_matching_id_sets', 'b3_b4_equivalent_scores', 'b3_b4_comparisons',
                  'runtime_cpu', 'runtime_session')
        categorical_fields = {'b3_b4_matching_id_sets', 'b3_b4_comparisons'}
        fields = tuple(field for field in fields if field in rows[0]
                       and ('pabp_variant' in rows[0] or field not in categorical_fields))
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(selected, key=lambda r: (profile_order(r['profile']), r['dataset'], r['distribution'],
                                                        -float(r['selectivity']), list(METHODS).index(r['method']))))
    for file in figures.glob('*.svg'):
        file.write_text('\n'.join(line.rstrip() for line in file.read_text().splitlines()) + '\n')
    print(f'Created {3 * len(profiles)} figures and {table} from {len(selected)} reference method summaries.')


if __name__ == '__main__':
    main()
