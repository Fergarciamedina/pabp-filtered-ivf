"""Run resumable B1–B4 comparisons over increasing prefixes of each source dataset."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from shutil import disk_usage
import tempfile
import uuid

# Set thread limits before loading NumPy or FAISS.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'

from run_benchmark import (add_paths, checked_run_id, environment, execute_cases,
                           load_workload, validate_measurement_options, validate_scenario)
from prepare_datasets import COHERE_SHARD_BYTES, DIMENSIONS, METRICS
from provenance import source_fingerprint
from run_suite import create_scenarios, default_experiment, export_suite
from runtime_resources import available_ram_bytes, require_disk, require_memory, required_ram_bytes
from scalability_inputs import (SOURCE_ROWS, ensure_sources, metadata_scores, prefix_checksums,
                                save_prefix_masks, stage_arrays)

ROOT = Path(__file__).resolve().parents[1]
GB = 10**9


def save_json(path: Path, content: dict) -> None:
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8')
    partial.replace(path)


def resolve_workloads(datasets, sizes, caps, scenarios):
    workloads = []
    for dataset in datasets:
        ceiling = min(SOURCE_ROWS[dataset], caps.get(dataset, SOURCE_ROWS[dataset]))
        for count in sorted({min(size, ceiling) for size in sizes}):
            for scenario in scenarios:
                validate_scenario(scenario, count)
            workloads.append({'dataset': dataset, 'base_count': count, 'profile': f'n{count}',
                              'metric': METRICS[dataset], 'cases': len(scenarios)})
    return workloads


def required_stage_bytes(dataset, count, queries, reserve):
    shard = max(COHERE_SHARD_BYTES) if dataset == 'cohere_wikipedia' else 0
    return int((count + queries) * DIMENSIONS[dataset] * 4 * 1.1) + shard + reserve


def fit_workloads(plan, args):
    ram = available_ram_bytes()
    free = disk_usage(args.work_dir).free
    selected, skipped = [], []
    for workload in plan['requested_workloads']:
        dataset, count = workload['dataset'], workload['base_count']
        memory_need = required_ram_bytes(count, DIMENSIONS[dataset])
        disk_need = required_stage_bytes(dataset, count, args.queries, int(args.min_local_free_gb * GB))
        if memory_need > ram or disk_need > free:
            skipped.append({**workload, 'required_ram_bytes': memory_need, 'required_disk_bytes': disk_need})
        else:
            selected.append(workload)
    if not selected or (skipped and not args.fit_resources):
        raise OSError(f'Workloads exceed available resources: {skipped}. '
                      'Use a smaller --sizes list or opt into --fit-resources.')
    return {
        **plan, 'workloads': selected, 'skipped_resources': skipped,
        'case_count': sum(work['cases'] for work in selected),
        'resource_snapshot': {'available_ram_bytes': ram, 'local_free_bytes': free},
    }


def run(args, plan, root, run_id):
    status_file = root / 'progress.json'
    state = json.loads(status_file.read_text()) if status_file.is_file() else {'completed': []}
    host = environment()
    host['runtime_session'] = uuid.uuid4().hex
    scenarios = plan['scenarios']
    distributions = {case['distribution'] for case in scenarios}
    selectivities = {case['selectivity'] for case in scenarios}
    for dataset in plan['datasets']:
        workloads = [work for work in plan['workloads'] if work['dataset'] == dataset
                     and f"{dataset}/{work['base_count']}" not in state['completed']]
        if not workloads:
            continue
        max_count = max(work['base_count'] for work in workloads)
        require_disk(args.work_dir, required_stage_bytes(dataset, max_count, args.queries,
                                                         int(args.min_local_free_gb * GB)))
        # Check memory again after a restart. The plan keeps its originally selected N values.
        require_memory(max_count, DIMENSIONS[dataset])
        sources = ensure_sources(args.source_root, dataset, max_count, args.download,
                                 int(args.min_source_free_gb * GB))
        with tempfile.TemporaryDirectory(prefix=f'pabp-{dataset}-', dir=args.work_dir) as work:
            args.data_dir = Path(work)
            prepared = stage_arrays(dataset, max_count, args.queries, sources, args.data_dir,
                                    root, args.min_local_free_gb)
            full, queries, info = load_workload(prepared, dataset, max_count, args.queries, METRICS[dataset])
            prefix_hashes = prefix_checksums(full, [item['base_count'] for item in workloads])
            scores = metadata_scores(full, distributions, args.seed)
            predicates = root / 'predicates' / dataset
            predicates.mkdir(parents=True, exist_ok=True)
            (args.data_dir / dataset / 'metadata').symlink_to(predicates, target_is_directory=True)
            stage_manifest = info['dataset_manifest']
            for workload in workloads:
                count, profile = workload['base_count'], workload['profile']
                key = f'{dataset}/{count}'
                args.resolved_count = count
                save_prefix_masks(predicates / profile, scores, count, selectivities, args.seed, prefix_hashes[count])
                prefix_info = {
                    **info, 'base_sha256': prefix_hashes[count], 'base_hash_scope': 'little_endian_float32_prefix_rows_v1',
                    'staged_base_sha256': stage_manifest['base_sha256'], 'staged_base_count': max_count,
                    'predicate_model': 'stable_id_ranking_v1',
                }
                print(f'{dataset}: N={count:,}, queries={len(queries)}, repetitions={args.repetitions}', flush=True)
                execute_cases(args, profile, dataset, scenarios, root / 'cases' / profile / dataset,
                              run_id, host, args.resume, workload=(full[:count], queries, prefix_info))
                state['completed'].append(key)
                save_json(status_file, state)
            del full, queries, scores

    export_suite(root, plan)
    print(f'Measurements saved to {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument('--work-dir', type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument('--dataset', nargs='+', choices=DIMENSIONS, default=list(DIMENSIONS))
    parser.add_argument('--sizes', nargs='+', type=int, help='Desired base counts')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/scalability.json')
    parser.add_argument('--run-id', default='categorical_by_n')
    parser.add_argument('--stage', choices=('plan', 'run', 'export'), default='plan')
    parser.add_argument('--download', action='store_true', help='Retain missing originals in the source store')
    parser.add_argument('--fit-resources', action='store_true', help='Record and skip sizes that do not fit')
    parser.add_argument('--min-local-free-gb', type=float, default=25)
    parser.add_argument('--min-source-free-gb', type=float, default=25)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not all(0 <= limit < float('inf') for limit in (args.min_local_free_gb, args.min_source_free_gb)):
        parser.error('Disk reserves must be finite and nonnegative')
    args.suite = True
    args.pabp_variant = 'categorical'
    args.source_root = args.data_dir.resolve()
    root = args.results_dir.resolve() / 'suites' / checked_run_id(args.run_id)
    path = root / 'plan.json'
    if args.stage == 'export':
        export_suite(root, json.loads(path.read_text(encoding='utf-8')))
        return
    overrides = json.loads(args.config.read_text(encoding='utf-8'))
    sizes = args.sizes or overrides.pop('sizes')
    overrides.pop('sizes', None)
    caps = overrides.pop('family_caps', {})
    config = default_experiment()
    unknown = set(overrides) - set(config)
    if unknown:
        parser.error(f'Unknown experiment settings: {sorted(unknown)}')
    config.update(overrides)
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        parser.error('Sizes must be positive integers')
    if any(name not in DIMENSIONS or type(cap) is not int or cap < 1 for name, cap in caps.items()):
        parser.error('Family caps must be positive integers keyed by dataset ID')
    for key in ('queries', 'repetitions', 'warmup', 'seed'):
        if type(config[key]) is not int:
            parser.error(f'{key} must be an integer')
        setattr(args, key, config[key])
    validate_measurement_options(args)
    scenarios = create_scenarios(config, full=False)
    datasets = list(dict.fromkeys(args.dataset))
    requested = resolve_workloads(datasets, sizes, caps, scenarios)
    plan = {
        'schema_version': 4, 'pabp_variant': args.pabp_variant, 'design': 'nested_source_prefixes',
        'code_sha256': source_fingerprint(), 'settings': config, 'scenarios': scenarios,
        'requested_sizes': sorted(set(sizes)), 'family_caps': caps, 'datasets': datasets,
        'requested_workloads': requested, 'requested_case_count': sum(x['cases'] for x in requested),
    }
    if os.environ.get('PABP_BUNDLED_REVISION'):
        plan['git_revision'] = os.environ['PABP_BUNDLED_REVISION']
    if args.stage == 'plan':
        print(json.dumps(plan, indent=2))
        return
    args.work_dir.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / f'.{args.run_id}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_file():
            if not args.resume:
                raise FileExistsError(f'{path} already exists; use --resume or a new run ID')
            previous = json.loads(path.read_text())
            if any(previous.get(k) != value for k, value in plan.items()):
                raise ValueError('The campaign plan changed. Use the original options and revision or a new run ID.')
            plan = previous
        else:
            plan = fit_workloads(plan, args)
            save_json(path, plan)
        if plan['skipped_resources']:
            print(f"Resource-limited workloads excluded: {plan['skipped_resources']}", flush=True)
        run(args, plan, root, args.run_id)


if __name__ == '__main__':
    main()
