"""Measure the effect of array versus list inputs to the same legalizer."""

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter


ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT.parent / 'benchmarks/legalization'
WORKLOADS = ('tetris', 'abacus', 'fbm')
VARIANTS = ('array', 'list')
PREPARATIONS = ('numpy', 'pandas', 'polars')
CROSSOVER_DESIGNS = ('ibm06_mpl6_placed', 'adaptec3_replace_global')
CROSSOVER_VARIANTS = tuple(f'{library}_{variant}' for library in PREPARATIONS
                           for variant in VARIANTS)
FIELDS = ('id', 'x_gp', 'y_gp', 'width', 'height')
THREADS = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                         'MKL_NUM_THREADS', 'POLARS_MAX_THREADS'), '1')
PHASES = ('construction', 'preprocess', 'conversion', 'kernel', 'writeback')
METRICS = ('conversion_wall_s', 'kernel_wall_s', 'conversion_plus_kernel_wall_s',
           'algorithm_phase_total_wall_s')
MEMORY = 'incremental_algorithm_peak_rss_bytes'
MEMORY_DELTA = 'list_minus_array_median_peak_rss_bytes'


def measure(workload, variant, path, cpu, preparation='numpy', *, crossover=False,
            kernel_module=None):
    os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, str(ROOT.parent / 'src' / workload))
    import numpy as np
    from benchmark import system_state
    from measurements import peak_rss_bytes, rss_bytes
    from prepare import load_design
    from validate import placement_digest, validate

    dataframe = None
    if preparation == 'pandas':
        from pandas import DataFrame

        dataframe = DataFrame
    elif preparation == 'polars':
        from polars import DataFrame

        dataframe = DataFrame
    import_start = perf_counter()
    legalize = importlib.import_module(kernel_module or f'{workload}_core').legalize
    kernel_import = perf_counter() - import_start
    system_start = system_state(cpu)
    baseline_rss = rss_bytes()
    start = perf_counter()
    design = load_design(path)
    parsing = perf_counter() - start
    cells = design['cells']
    rows = design['rows' if workload == 'tetris' else 'legal_rows']
    times = {}

    start = perf_counter()
    if dataframe is None:
        values = [np.asarray(cells['id'], dtype=np.int64)]
        values.extend(np.asarray(cells[field], dtype=np.float64) for field in FIELDS[1:])
        fixed = np.asarray(cells['fixed'], dtype=np.bool_)
    else:
        frame = dataframe({field: cells[field] for field in (*FIELDS, 'fixed')})
    times['construction'] = perf_counter() - start

    start = perf_counter()
    if preparation == 'pandas':
        selected = frame.loc[~frame['fixed']].sort_values(['x_gp', 'id'], kind='stable')
    elif preparation == 'polars':
        selected = frame.filter(~frame['fixed']).sort(['x_gp', 'id'], maintain_order=True)
    else:
        movable = ~fixed
        ids = values[0][movable]
        if workload == 'fbm':
            order = np.argsort(ids, kind='stable')
        else:
            order = np.lexsort((ids, values[1][movable]))
        values = [value[movable][order] for value in values]
    times['preprocess'] = perf_counter() - start

    times['conversion'] = 0.0
    if dataframe is not None:
        start = perf_counter()
        # Keep a canonical ID array for the same write-back in both variants.
        output_ids = selected['id'].to_numpy()
        if variant == 'array':
            inputs = [output_ids, *(selected[field].to_numpy() for field in FIELDS[1:])]
        else:
            to_list = 'tolist' if preparation == 'pandas' else 'to_list'
            inputs = [output_ids.tolist(),
                      *(getattr(selected[field], to_list)() for field in FIELDS[1:])]
        times['conversion'] = perf_counter() - start
    else:
        output_ids = values[0]
        inputs = values
    if dataframe is None and variant == 'list':
        start = perf_counter()
        inputs = [value.tolist() for value in values]
        times['conversion'] = perf_counter() - start

    start = perf_counter()
    x, y, checks = legalize(*inputs, rows)
    times['kernel'] = perf_counter() - start

    start = perf_counter()
    result = {'id': output_ids.copy(), 'x': x.copy(), 'y': y.copy()}
    times['writeback'] = perf_counter() - start
    algorithm_peak_rss = peak_rss_bytes()

    start = perf_counter()
    validation = validate(design, result)
    digest = placement_digest(result)
    validation_time = perf_counter() - start
    system_end = system_state(cpu)
    audit = {}
    if kernel_module is not None:
        audit['kernel_module_import_wall_s'] = kernel_import
    if crossover:
        input_digest = hashlib.sha256()
        for field, column in zip(FIELDS, inputs):
            dtype = np.int64 if field == 'id' else np.float64
            if variant == 'array' and (
                    not isinstance(column, np.ndarray) or column.dtype != dtype):
                raise ValueError(f'Unexpected array type for {field}: {preparation}')
            if variant == 'list' and not isinstance(column, list):
                raise ValueError(f'Expected a Python list for {field}: {preparation}')
            input_digest.update(np.asarray(column, dtype=dtype).tobytes())
        audit['prepared_input_digest'] = input_digest.hexdigest()
    return {
        'cpu': cpu, 'parsing_wall_s': parsing, 'validation_wall_s': validation_time,
        **{f'{phase}_wall_s': times[phase] for phase in PHASES},
        'conversion_plus_kernel_wall_s': times['conversion'] + times['kernel'],
        'algorithm_phase_total_wall_s': sum(times.values()),
        'process_baseline_rss_bytes': baseline_rss,
        'algorithm_total_peak_rss_cumulative_bytes': algorithm_peak_rss,
        MEMORY: max(0, algorithm_peak_rss - baseline_rss),
        'candidate_checks': checks, 'placement_digest': digest, **validation, **audit,
        **{f'{key}_start': value for key, value in system_start.items()},
        **{f'{key}_end': value for key, value in system_end.items()},
    }


def check_equivalence(pair, references):
    for row in pair:
        if not row.get('legal', True) or any(row.get(key, 0) for key in
                ('overlap_count', 'fixed_overlap_count', 'row_leak_count', 'site_error_count')):
            raise ValueError(f'Illegal placement: {row["workload"]}, {row["design"]}')
        key = row['workload'], row['design']
        signature = row['placement_digest'], row['candidate_checks'], row.get('prepared_input_digest')
        if references.setdefault(key, signature) != signature:
            raise ValueError(f'Placement, candidate-count or prepared-input mismatch: {key}, '
                             f'repetition {row["repetition"]}, {row.get("variant", row.get("engine"))}')


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, output):
    with_memory = MEMORY in rows[0]
    groups = defaultdict(list)
    for row in rows:
        groups[row['workload'], row['design'], row['variant']].append(row)
    design_rows = []
    speedup_metrics = METRICS[1:]
    for workload, design in sorted({key[:2] for key in groups}):
        row = {'workload': workload, 'design': design,
               'repetitions_per_variant': len(groups[workload, design, 'array'])}
        for metric in (*METRICS, MEMORY) if with_memory else METRICS:
            for variant in VARIANTS:
                row[f'{variant}_median_{metric}'] = median(
                    run[metric] for run in groups[workload, design, variant]
                )
            if metric in speedup_metrics:
                row[f'{metric}_speedup'] = (row[f'array_median_{metric}']
                                            / row[f'list_median_{metric}'])
        if with_memory:
            row[MEMORY_DELTA] = row[f'list_median_{MEMORY}'] - row[f'array_median_{MEMORY}']
        design_rows.append(row)

    workload_rows = []
    for workload in sorted({row['workload'] for row in design_rows}):
        designs = [row for row in design_rows if row['workload'] == workload]
        summary = {'workload': workload, 'designs': len(designs)}
        for metric in speedup_metrics:
            ratios = [row[f'{metric}_speedup'] for row in designs]
            summary[f'{metric}_geomean_speedup'] = geometric_mean(ratios)
            summary[f'{metric}_min_speedup'] = min(ratios)
            summary[f'{metric}_max_speedup'] = max(ratios)
        if with_memory:
            memory_deltas = [row[MEMORY_DELTA] for row in designs]
            summary[f'median_design_{MEMORY_DELTA}'] = median(memory_deltas)
            summary[f'min_design_{MEMORY_DELTA}'] = min(memory_deltas)
            summary[f'max_design_{MEMORY_DELTA}'] = max(memory_deltas)
        workload_rows.append(summary)
    write_csv(output / 'by_design.csv', design_rows)
    write_csv(output / 'by_workload.csv', workload_rows)


def summarize_crossover(rows, output):
    designs = defaultdict(dict)
    for row in rows:
        block = designs[row['design']].setdefault(row['block'], {})
        condition = row['preparation'], row['variant']
        if condition in block:
            raise ValueError(f'Duplicate crossover condition in block {row["block"]}')
        block[condition] = row
    expected = {(library, variant) for library in PREPARATIONS for variant in VARIANTS}
    summary = []
    elapsed = 'algorithm_phase_total_wall_s'
    metrics = (*(f'{phase}_wall_s' for phase in PHASES), elapsed, MEMORY)
    for design, blocks in sorted(designs.items()):
        if any(set(block) != expected for block in blocks.values()):
            raise ValueError(f'Incomplete crossover block: {design}')
        for library in PREPARATIONS:
            for variant in VARIANTS:
                condition = library, variant
                entry = {'design': design, 'preparation': library, 'variant': variant,
                         'repetitions': len(blocks)}
                for metric in metrics:
                    entry[f'median_{metric}'] = median(
                        block[condition][metric] for block in blocks.values()
                    )
                entry['paired_speedup_vs_numpy_same_input'] = median(
                    block['numpy', variant][elapsed] / block[condition][elapsed]
                    for block in blocks.values()
                )
                entry['paired_speedup_vs_same_preparation_array'] = median(
                    block[library, 'array'][elapsed] / block[condition][elapsed]
                    for block in blocks.values()
                )
                summary.append(entry)
    write_csv(output / 'by_design.csv', summary)


def run_suite(args, output):
    rng = random.Random(0)
    workloads = ('abacus',) if args.crossover else WORKLOADS
    variants = CROSSOVER_VARIANTS if args.crossover else VARIANTS
    blocks = [(workload, design, repetition)
              for workload in workloads for design in args.designs
              for repetition in range(1, args.repetitions + 1)]
    rng.shuffle(blocks)
    schedule = []
    for block, (workload, design, repetition) in enumerate(blocks, 1):
        order = rng.sample(variants, k=len(variants))
        schedule.append(dict(block=block, workload=workload, design=design,
                             repetition=repetition, order=order))
    metadata = {
        'command': sys.argv, 'python': sys.version, 'platform': platform.platform(),
        'numpy': importlib.metadata.version('numpy'), 'cpu': args.cpu,
        'benchmark_directory': str(args.benchmarks.resolve()), 'threads': THREADS,
        'seed': 0, 'planned_runs': len(variants) * len(schedule), 'schedule': schedule,
        'memory_metric': 'Process peak RSS through write-back minus current RSS before parsing, '
                         'clamped at zero. Baseline follows common imports and kernel loading.',
    }
    if args.crossover:
        metadata['packages'] = {name: importlib.metadata.version(name) for name in PREPARATIONS}
    (output / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')

    rows, references = [], {}
    environment = os.environ | THREADS
    with (output / 'raw.csv').open('x', newline='') as stream:
        writer = None
        for block in schedule:
            pair = []
            for position, variant in enumerate(block['order'], 1):
                job = {key: block[key] for key in ('block', 'workload', 'design', 'repetition')}
                job.update(block_position=position, variant=variant)
                if args.crossover:
                    job['preparation'], job['variant'] = variant.split('_')
                print(f"{job['block']}/{len(schedule)} {job['workload']} {job['design']} "
                      f"repetition {job['repetition']} {variant}", flush=True)
                command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                           job['workload'], variant,
                           str((args.benchmarks / job['design']).resolve()),
                           '--cpu', str(args.cpu)]
                completed = subprocess.run(command, env=environment, check=True,
                                           stdout=subprocess.PIPE, text=True)
                pair.append(job | json.loads(completed.stdout))
            check_equivalence(pair, references)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=pair[0].keys())
                writer.writeheader()
            writer.writerows(pair)
            stream.flush()
            rows.extend(pair)
    if args.crossover:
        if len(rows) != metadata['planned_runs']:
            raise ValueError('Incomplete crossover run')
        summarize_crossover(rows, output)
    else:
        summarize(rows, output)
    (output / 'COMPLETE').write_text(f'{len(rows)} validated runs\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot', action='store_true', help='one pair per legalizer on adaptec1')
    mode.add_argument('--crossover', action='store_true',
                      help='Abacus only, with all six preparation/input combinations per block')
    parser.add_argument('--designs', nargs='+')
    parser.add_argument('--repetitions', type=int)
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--cpu', type=int, default=14)
    parser.add_argument('--worker', nargs=3, metavar=('WORKLOAD', 'VARIANT', 'DESIGN'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error(f'CPU {args.cpu} is not available in the current affinity mask')
    if args.worker:
        workload, variant, path = args.worker
        preparation = 'numpy'
        crossover = workload == 'abacus' and variant in CROSSOVER_VARIANTS
        if crossover:
            preparation, variant = variant.split('_')
        if workload not in WORKLOADS or variant not in VARIANTS:
            parser.error('unknown worker workload or variant')
        if any(os.environ.get(key) != value for key, value in THREADS.items()):
            parser.error('worker requires single-thread environment; start the parent runner')
        print(json.dumps(measure(workload, variant, Path(path), args.cpu, preparation,
                                 crossover=crossover), allow_nan=False))
        return

    if args.pilot and (args.designs is not None or args.repetitions is not None):
        parser.error('--pilot cannot be combined with --designs or --repetitions')
    if not args.benchmarks.is_dir():
        parser.error(f'benchmark directory does not exist: {args.benchmarks}')
    available = {path.name for path in args.benchmarks.iterdir() if path.is_dir()}
    default_designs = CROSSOVER_DESIGNS if args.crossover else sorted(available)
    args.designs = ['adaptec1_replace_global'] if args.pilot else args.designs or default_designs
    if args.repetitions is None:
        args.repetitions = 1 if args.pilot else 3 if args.crossover else 5
    if not args.designs or set(args.designs) - available:
        parser.error('select at least one existing benchmark design')
    if len(set(args.designs)) != len(args.designs) or args.repetitions < 1:
        parser.error('designs must be unique and repetitions must be positive')
    if args.results is None:
        args.results = ROOT / 'generated' / ('abacus_crossover' if args.crossover else 'representation_ablation')
    args.results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='pilot-' if args.pilot else 'run-', dir=args.results))
    print(f'Results directory: {output.resolve()}', flush=True)
    run_suite(args, output)


if __name__ == '__main__':
    main()
