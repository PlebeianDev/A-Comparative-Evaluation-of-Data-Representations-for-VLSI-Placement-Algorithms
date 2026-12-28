import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
from zoneinfo import ZoneInfo


EXPERIMENTS = Path(__file__).parents[2]
RESULTS = EXPERIMENTS / 'results/replace'
OUTPUTS = EXPERIMENTS / 'outputs/replace'
BENCHMARKS = EXPERIMENTS / 'benchmarks/replace'
IMPLEMENTATIONS = {
    'shared_numpy': ('controlled', 'numpy'),
    'shared_pandas_numpy': ('controlled', 'pandas_numpy'),
    'shared_polars_numpy': ('controlled', 'polars_numpy'),
    'independent_numpy': ('backend_specific', 'numpy'),
    'independent_pandas': ('backend_specific', 'pandas_numpy'),
    'independent_polars': ('backend_specific', 'polars_numpy'),
    'hybrid_pandas_numpy': ('backend_specific', 'pandas_direct'),
    'hybrid_polars_numpy': ('backend_specific', 'polars_direct')
}
EXACT_IMPLEMENTATIONS = {
    'shared_numpy', 'shared_pandas_numpy', 'shared_polars_numpy',
    'independent_numpy', 'hybrid_pandas_numpy', 'hybrid_polars_numpy'
}
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'POLARS_MAX_THREADS')

from measurements import Measurements, peak_rss_bytes, rss_bytes
from placement_io import write_placement
from prepare import load_design
from validate import validate


class RunLogger:
    def __init__(self, path):
        self.stream = path.open('x')

    def write(self, message):
        print(message, flush=True)
        print(message, file=self.stream, flush=True)

    def close(self):
        self.stream.close()


def run_id():
    return datetime.now(ZoneInfo('Europe/Athens')).strftime('%Y%m%d_%H%M%S_%f')


def read_text(path, default='unavailable'):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def choose_cpu(requested=None):
    available = sorted(os.sched_getaffinity(0))
    if requested is not None:
        if requested not in available:
            raise ValueError(f'CPU {requested} is outside the available affinity {available}')
        return requested
    first_thread = {}
    for cpu in available:
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        key = (read_text(topology / 'physical_package_id'), read_text(topology / 'core_id'))
        first_thread.setdefault(key, cpu)
    candidates = [cpu for cpu in first_thread.values() if cpu != 0]
    return max(candidates or available)


def cpu_temperature_celsius():
    for directory in Path('/sys/class/hwmon').glob('hwmon*'):
        if read_text(directory / 'name') == 'k10temp':
            value = read_text(directory / 'temp1_input', '')
            if value:
                return float(value) / 1000
    return None


def system_state(cpu):
    frequency = Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq')
    current = read_text(frequency / 'scaling_cur_freq', '')
    return {
        'cpu_frequency_khz': int(current) if current else None,
        'cpu_governor': read_text(frequency / 'scaling_governor'),
        'cpu_energy_preference': read_text(frequency / 'energy_performance_preference'),
        'load_average_1m': os.getloadavg()[0],
        'cpu_temperature_celsius': cpu_temperature_celsius()
    }


def run_worker(flow, configuration, benchmark, options, placement_output=None, *, affinity=None):
    cpu = int(os.environ['PVP_BENCHMARK_CPU'])
    os.sched_setaffinity(0, {cpu} if affinity is None else affinity)
    system_start = system_state(cpu)
    measurements = Measurements()
    process_wall_start, process_cpu_start = perf_counter(), process_time()
    process_baseline_rss = rss_bytes()
    with measurements.phase('parsing'):
        design = load_design(benchmark)
    with measurements.phase('algorithm_total'):
        result, phases = __import__(flow).run(configuration, design, options, measurements)
    with measurements.phase('validation'):
        checks = validate(design, result, phases['overflow'], options['overflow_target'])
        if not checks['converged']:
            raise RuntimeError(f"Placement did not converge: overflow={phases['overflow']:.4f}")
    with measurements.phase('serialization'):
        if placement_output:
            write_placement(design, result, placement_output)
    system_end = system_state(cpu)

    values = measurements.values
    movable_cells = checks['placed_cells']
    kernel_wall = sum(values[f'{name}_wall_s'] for name in
                      ('initial_place', 'setup', 'optimization_initialization', 'optimization'))
    algorithm_wall = sum(values[f'{name}_wall_s'] for name in
                         ('construction', 'preprocess', 'conversion', 'writeback')) + kernel_wall
    phases.pop('history', None)
    process_peak_rss = peak_rss_bytes()
    return {
        'design': design['name'], 'flow': flow, 'configuration': configuration,
        'movable_cells': movable_cells, **phases, **values,
        'algorithm_phase_total_wall_s': algorithm_wall,
        'kernel_wall_s': kernel_wall,
        'backend_overhead_wall_s': max(0.0, algorithm_wall - kernel_wall),
        'algorithm_us_per_cell': algorithm_wall * 1e6 / movable_cells,
        'kernel_us_per_cell': kernel_wall * 1e6 / movable_cells,
        'process_wall_s': perf_counter() - process_wall_start,
        'process_cpu_s': process_time() - process_cpu_start,
        'process_baseline_rss_bytes': process_baseline_rss,
        'process_peak_rss_bytes': process_peak_rss,
        'process_incremental_peak_rss_bytes': max(0, process_peak_rss - process_baseline_rss),
        'peak_bytes_per_cell': max(0, process_peak_rss - process_baseline_rss) / movable_cells,
        'serialization_performed': bool(placement_output), 'cpu': cpu,
        **{f'{key}_start': value for key, value in system_start.items()},
        **{f'{key}_end': value for key, value in system_end.items()},
        '_digest': checks['digest']
    }


def worker_command(flow, configuration, benchmark, options, placement=None):
    command = [sys.executable, str(Path(__file__)), '--worker', flow, configuration,
               str(benchmark), '--max-iterations', str(options['max_iterations']),
               '--initial-iterations', str(options['initial_iterations']),
               '--grid-count', str(options['grid_count']), '--overflow',
               str(options['overflow_target']), '--density-scale', str(options['density_scale'])]
    if placement:
        command.extend(['--placement-output', str(placement)])
    return command


def execute(command, environment, logger):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env=environment, bufsize=1)

    def relay():
        for line in process.stderr:
            logger.write(line.rstrip())

    thread = threading.Thread(target=relay)
    thread.start()
    output = process.stdout.read()
    return_code = process.wait()
    thread.join()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command, output=output)
    return json.loads(output)


def cpu_model():
    with open('/proc/cpuinfo') as cpuinfo:
        for line in cpuinfo:
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor()


def environment_data(identifier, benchmarks, repetitions, options, implementations,
                     environment, schedule, write_placements, cpu, warmup):
    packages = {}
    for package in ('numpy', 'pandas', 'polars', 'scipy'):
        packages[package] = importlib.metadata.version(package)
    return {
        'run_id': identifier, 'created_at': datetime.now(ZoneInfo('Europe/Athens')).isoformat(),
        'designs': [path.name for path in benchmarks],
        'repetitions': repetitions, 'options': options,
        'implementations': {name: IMPLEMENTATIONS[name] for name in implementations},
        'schedule': schedule, 'random_seed': 0,
        'benchmark_cpu': cpu, 'suite_warmup': warmup,
        'system_state_at_start': system_state(cpu),
        'write_placements': write_placements, 'command': sys.argv,
        'threads': {key: environment[key] for key in THREAD_VARIABLES},
        'python': sys.version, 'platform': platform.platform(), 'cpu_model': cpu_model(),
        'packages': packages
    }


def run_parent(benchmarks, repetitions, options, implementations, results, outputs,
               write_placements, cpu, warmup):
    identifier = run_id()
    raw = results / f'replace_raw_{identifier}.csv'
    log = results / f'replace_terminal_{identifier}.log'
    environment_path = results / f'replace_environment_{identifier}.json'
    placement_root = outputs / identifier
    results.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(log)
    randomizer = random.Random(0)
    variants = [(name, *IMPLEMENTATIONS[name]) for name in implementations]
    blocks = [(benchmark, repetition) for repetition in range(1, repetitions + 1)
              for benchmark in benchmarks]
    randomizer.shuffle(blocks)
    jobs = []
    for block, (benchmark, repetition) in enumerate(blocks, 1):
        block_variants = variants.copy()
        randomizer.shuffle(block_variants)
        jobs.extend((*variant, benchmark, repetition, block, position)
                    for position, variant in enumerate(block_variants, 1))
    environment = os.environ.copy()
    environment.update({variable: '1' for variable in THREAD_VARIABLES})
    environment['PVP_BENCHMARK_CPU'] = str(cpu)
    schedule = 'randomized consecutive flow/configuration blocks'
    environment_path.write_text(json.dumps(
        environment_data(identifier, benchmarks, repetitions, options, implementations,
                         environment, schedule, write_placements, cpu, warmup),
        indent=2
    ) + '\n')

    digests = {}
    writer = None
    try:
        if warmup:
            warmup_options = options | {'max_iterations': 20, 'overflow_target': 1.0}
            logger.write(f'Starting suite warm-up on CPU {cpu}')
            warmup_row = execute(
                worker_command('controlled', 'numpy', min(benchmarks), warmup_options),
                environment, logger
            )
            logger.write(f"Finished suite warm-up: {warmup_row['algorithm_total_wall_s']:.3f}s")
        with raw.open('x', newline='') as result_file:
            for implementation, flow, configuration, benchmark, repetition, block, position in jobs:
                label = f'{benchmark.name} {implementation} run {repetition}'
                logger.write(f'Starting {label}')
                placement = None
                if write_placements and repetition == 1:
                    placement = placement_root / benchmark.name / (
                        f'{benchmark.name}_replace_{implementation}_global.pl'
                    )
                row = execute(worker_command(flow, configuration, benchmark, options, placement),
                              environment, logger)
                digest = row.pop('_digest')
                key = row['design'], repetition
                if implementation in EXACT_IMPLEMENTATIONS:
                    digests.setdefault(key, set()).add(digest)
                row.update(implementation=implementation, repetition=repetition,
                           block=block, block_position=position)
                if writer is None:
                    writer = csv.DictWriter(result_file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                result_file.flush()
                logger.write(f"Finished {label}: {row['algorithm_total_wall_s']:.3f}s "
                             f"iterations={row['iterations']} overflow={row['overflow']:.4f}")
        failures = [key for key, values in digests.items() if len(values) != 1]
        if failures:
            raise ValueError(f'Shared and hybrid implementations differ: {failures}')
        logger.write(f'Wrote {raw}')
        logger.write(f'Wrote {environment_path}')
        logger.write(f'Wrote {log}')
    finally:
        logger.close()


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', nargs=3, metavar=('FLOW', 'CONFIGURATION', 'BENCHMARK'))
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--designs', nargs='+')
    parser.add_argument('--implementations', nargs='+', choices=IMPLEMENTATIONS,
                        default=list(IMPLEMENTATIONS))
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--max-iterations', type=int, default=2000)
    parser.add_argument('--initial-iterations', type=int, default=30)
    parser.add_argument('--grid-count', type=int, default=256)
    parser.add_argument('--overflow', type=float, default=0.10)
    parser.add_argument('--density-scale', type=float, default=100.0)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--outputs', type=Path, default=OUTPUTS)
    parser.add_argument('--no-write-placements', action='store_true')
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--no-warmup', action='store_true')
    parser.add_argument('--placement-output', type=Path)
    return parser.parse_args()


def main():
    args = parse_arguments()
    options = {'max_iterations': args.max_iterations,
               'initial_iterations': args.initial_iterations,
               'grid_count': args.grid_count, 'overflow_target': args.overflow,
               'density_scale': args.density_scale}
    if args.worker:
        print(json.dumps(run_worker(*args.worker, options, args.placement_output)))
        return
    cpu = choose_cpu(args.cpu)
    available = {path.name: path for path in args.benchmarks.iterdir() if path.is_dir()}
    names = args.designs or sorted(available)
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f'Unknown designs: {sorted(missing)}')
    run_parent([available[name] for name in names], args.repetitions, options,
               args.implementations, args.results, args.outputs,
               not args.no_write_placements, cpu, not args.no_warmup)


if __name__ == '__main__':
    main()
