"""Create comparison figures and tables from published scenario summaries."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS = {'exact_prefilter': 'B1 Exact', 'ivf_postfilter': 'B2 Post-filter',
           'faiss_bitmap': 'B3 Bitmap', 'pabp': 'B4 PABP'}
COLORS = {'exact_prefilter': '#6a4c93', 'ivf_postfilter': '#d97706',
          'faiss_bitmap': '#167a91', 'pabp': '#bd3155'}
DATASETS = ('sift_128', 'gist_960', 'deep_96', 'glove_100', 'cohere_wikipedia')
SELECTIVITIES = (0.5, 0.1, 0.01, 0.001)


def reference(row):
    return (int(row['nlist']) == 128 and int(row['nprobe']) == 8
            and int(row['block_size']) == 64 and int(row['candidate_budget']) == 100)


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
    if len(selected) != 320 or len(index) != 320:
        raise ValueError('Expected one reference row per method, profile, dataset, distribution and selectivity')
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)

    for profile in ('small', 'medium'):
        for measure, ylabel, filename, log in (
            ('p50_latency_ms', 'Median query latency (ms)', 'latency', True),
            ('mean_recall_at_10', 'Filtered Recall@10', 'recall', False),
        ):
            fig, axes = plt.subplots(1, 5, figsize=(15, 3.9), sharey=not log)
            for ax, dataset in zip(axes, DATASETS):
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
            axes[0].set_ylabel(ylabel)
            fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False)
            fig.tight_layout(rect=(0, 0, 1, .90))
            fig.savefig(figures / f'{profile}_{filename}_all_methods.svg', bbox_inches='tight')
            plt.close(fig)

    table = args.output / 'reference_comparison.csv'
    with table.open('w', newline='', encoding='utf-8') as output:
        fields = ('profile', 'dataset', 'distribution', 'selectivity', 'method', 'vector_count',
                  'queries', 'timed_searches', 'mean_recall_at_10', 'mean_completeness',
                  'p50_latency_ms', 'p95_latency_ms', 'qps_sequential', 'mean_ids_examined',
                  'block_skip_fraction', 'build_seconds', 'pabp_build_seconds', 'peak_rss_bytes')
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(selected, key=lambda r: (r['profile'], r['dataset'], r['distribution'],
                                                        -float(r['selectivity']), list(METHODS).index(r['method']))))
    print(f'Created four figures and {table} from {len(selected)} reference method summaries.')


if __name__ == '__main__':
    main()
