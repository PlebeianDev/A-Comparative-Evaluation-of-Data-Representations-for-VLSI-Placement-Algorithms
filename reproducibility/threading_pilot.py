"""Compare one and four library threads using the original placement workers."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent
DESIGNS = {
    'abacus': ('ibm06_mpl6_placed', 'adaptec3_replace_global'),
    'replace': ('adaptec2', 'adaptec4'),
}
IMPLEMENTATIONS = {
    'replace': ('shared_numpy', 'hybrid_pandas_numpy', 'hybrid_polars_numpy'),
    'abacus': ('shared_numpy', 'hybrid_pandas_numpy', 'hybrid_polars_numpy',
               'independent_polars'),
}
OPTIONS = {
    'max_iterations': 2000, 'initial_iterations': 30, 'grid_count': 256,
    'overflow_target': 0.10, 'density_scale': 100.0,
}
PHASES = tuple(f'{name}_wall_s' for name in
               ('construction', 'preprocess', 'conversion', 'kernel', 'writeback'))
RUNTIME = 'algorithm_phase_total_wall_s'
MEMORY = 'incremental_algorithm_peak_rss_bytes'
THREAD_VARIABLES = (
    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'POLARS_MAX_THREADS',
    'NUMEXPR_MAX_THREADS', 'NUMEXPR_NUM_THREADS',
)


def physical_cores(requested):
    available = os.sched_getaffinity(0)
    if requested and (len(set(requested)) != 4 or not set(requested) <= available):
        raise ValueError('Specify four distinct CPUs in the available affinity mask')
    cores = {}
    for cpu in requested or sorted(available):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        core = tuple((topology / name).read_text().strip()
                     for name in ('physical_package_id', 'core_id'))
        cores.setdefault(core, cpu)
    if len(cores) < 4:
        raise ValueError('The pilot requires four available, distinct physical cores')
    return list(cores.values())[:4]


def measure(workload, design, implementation, cpus):
    # Numerical libraries must see the worker mask before their first import.
    os.sched_setaffinity(0, cpus)
    sys.path.insert(0, str(CODE / 'src' / workload))
    import benchmark

    benchmark_family = 'legalization' if workload == 'abacus' else workload
    path = CODE / 'benchmarks' / benchmark_family / design
    settings = {'affinity': cpus}
    fft_workers = None
    if workload == 'replace':
        from scipy import fft

        flow, configuration = benchmark.IMPLEMENTATIONS[implementation]
        with fft.set_workers(len(cpus)):
            fft_workers = fft.get_workers()
            row = benchmark.run_worker(flow, configuration, path, OPTIONS, **settings)
    else:
        row = benchmark.run_worker(implementation, path, **settings)
        if not row['legal'] or any(row[key] for key in
                ('overlap_count', 'fixed_overlap_count', 'row_leak_count', 'site_error_count')):
            raise ValueError(f'Illegal placement: {design}, {implementation}')
    if os.sched_getaffinity(0) != set(cpus):
        raise ValueError(f'Worker affinity differs from the requested mask: {cpus}')
    polars = sys.modules.get('polars')
    polars_threads = polars.thread_pool_size() if polars else None
    if 'polars' in implementation and polars_threads != len(cpus):
        raise ValueError(f'Unexpected Polars thread pool size: {polars_threads}')
    phases = [row[phase] for phase in PHASES]
    if any(not math.isfinite(value) or value < 0 for value in phases) or not sum(phases):
        raise ValueError(f'Invalid phase timing: {design}, {implementation}')
    return {
        **row, 'workload': workload, 'implementation': implementation,
        'threads': len(cpus), 'affinity': sorted(cpus),
        'polars_pool_threads': polars_threads, 'scipy_fft_workers': fft_workers,
        RUNTIME: sum(phases),
        MEMORY: max(0, row['algorithm_total_peak_rss_cumulative_bytes']
                       - row['process_baseline_rss_bytes']),
    }


def summary_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['workload'], row['design'], row['implementation']].setdefault(
            row['repetition'], {}
        )[row['threads']] = row
    summary = []
    for (workload, design, implementation), repetitions in groups.items():
        pairs = [(pair[1], pair[4]) for pair in repetitions.values()]
        result = {'workload': workload, 'design': design, 'implementation': implementation,
                  'pairs': len(pairs)}
        for metric in (*PHASES, RUNTIME, MEMORY):
            result[f'one_thread_median_{metric}'] = median(one[metric] for one, _ in pairs)
            result[f'four_threads_median_{metric}'] = median(four[metric] for _, four in pairs)
        ratios = [one[RUNTIME] / four[RUNTIME] for one, four in pairs]
        result['median_paired_runtime_speedup'] = median(ratios)
        result['min_paired_runtime_speedup'] = min(ratios)
        result['max_paired_runtime_speedup'] = max(ratios)
        result['four_threads_faster_pairs'] = sum(ratio > 1 for ratio in ratios)
        summary.append(result)
    return summary


def summarize(rows, path):
    summary = summary_rows(rows)
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


def run(args):
    cpus = physical_cores(args.cpus)
    jobs = args.design or [f'{workload}/{design}' for workload, designs in DESIGNS.items()
                           for design in designs]
    if args.repetitions < 1 or len(jobs) != len(set(jobs)):
        raise ValueError('Use at least one repetition and list each design only once')
    randomizer = random.Random(0)
    blocks = [(job, repetition) for job in jobs for repetition in range(1, args.repetitions + 1)]
    randomizer.shuffle(blocks)
    masks = {1: cpus[:1], 4: cpus}
    # Remove inherited pinning controls so runtimes see the same worker mask.
    env = os.environ.copy()
    for key in ('GOMP_CPU_AFFINITY', 'KMP_AFFINITY', 'OMP_PLACES', 'OMP_PROC_BIND',
                'OPENBLAS_DEFAULT_NUM_THREADS'):
        env.pop(key, None)
    env.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1')

    args.results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='pilot-', dir=args.results))
    packages = {name: importlib.metadata.version(name) for name in
                ('numpy', 'scipy', 'pandas', 'polars')}
    try:
        packages['pyarrow'] = importlib.metadata.version('pyarrow')
    except importlib.metadata.PackageNotFoundError:
        pass
    metadata = {
        'affinity': masks, 'thread_variables': THREAD_VARIABLES,
        'thread_settings': {count: dict.fromkeys(THREAD_VARIABLES, str(count)) for count in masks},
        'fixed_environment': {key: env[key] for key in ('OMP_DYNAMIC', 'MKL_DYNAMIC', 'OMP_MAX_ACTIVE_LEVELS')},
        'replace_options': OPTIONS, 'designs': jobs, 'implementations': IMPLEMENTATIONS,
        'repetitions': args.repetitions, 'random_seed': 0, 'platform': platform.platform(),
        'python': sys.version, 'command': sys.argv,
        'packages': packages,
    }
    (output / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(output, flush=True)
    rows = []
    abacus_references = {}
    with (output / 'raw.jsonl').open('x') as raw:
        for block, (job, repetition) in enumerate(blocks, 1):
            workload, design = job.split('/')
            variants = [(implementation, count) for implementation in IMPLEMENTATIONS[workload]
                        for count in masks]
            randomizer.shuffle(variants)
            for position, (implementation, count) in enumerate(variants, 1):
                mask = masks[count]
                worker_env = {**env, **metadata['thread_settings'][count],
                              'PVP_BENCHMARK_CPU': str(mask[0])}
                command = [sys.executable, __file__, '--worker', workload, design, implementation,
                           '--cpus', *map(str, mask)]
                print(f'Block {block}/{len(blocks)} · {job} · {implementation} · {count} thread(s)',
                      flush=True)
                result = subprocess.run(command, env=worker_env, stdout=subprocess.PIPE,
                                        text=True, check=True)
                row = json.loads(result.stdout)
                if workload == 'abacus':
                    signature = row['_digest'], row['candidate_checks']
                    if abacus_references.setdefault(design, signature) != signature:
                        raise ValueError(f'Abacus placement or candidate-count mismatch: {design}')
                row.update(block=block, repetition=repetition, block_position=position)
                raw.write(json.dumps(row, allow_nan=False) + '\n')
                raw.flush()
                rows.append(row)
    expected = sum(len(IMPLEMENTATIONS[job.split('/')[0]]) * len(masks) for job in jobs)
    if len(rows) != expected * args.repetitions:
        raise ValueError('Incomplete pilot schedule')
    summarize(rows, output / 'by_design.csv')
    (output / 'COMPLETE').write_text(f'{len(rows)} validated runs\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', nargs='+', choices=[
        f'{workload}/{design}' for workload, designs in DESIGNS.items() for design in designs
    ])
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--cpus', nargs='+', type=int)
    parser.add_argument('--results', type=Path, default=ROOT / 'generated/threading_pilot')
    parser.add_argument('--worker', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(*args.worker, args.cpus), allow_nan=False))
    else:
        run(args)


if __name__ == '__main__':
    main()
