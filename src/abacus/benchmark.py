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
RESULTS = EXPERIMENTS / 'results/abacus'
OUTPUTS = EXPERIMENTS / 'outputs/abacus'
BENCHMARKS = EXPERIMENTS / 'benchmarks/legalization'
IMPLEMENTATIONS = {
    'shared_numpy': 'shared_numpy',
    'shared_pandas_numpy': 'shared_pandas_numpy',
    'shared_polars_numpy': 'shared_polars_numpy',
    'independent_numpy': 'independent_numpy',
    'independent_pandas': 'independent_pandas',
    'independent_polars': 'independent_polars',
    'hybrid_pandas_numpy': 'hybrid_pandas_numpy',
    'hybrid_polars_numpy': 'hybrid_polars_numpy'
}
PHASES = ('construction', 'preprocess', 'conversion', 'kernel', 'writeback')
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'POLARS_MAX_THREADS')

from measurements import Measurements, peak_rss_bytes, rss_bytes
from placement_io import write_placement
from prepare import load_design
from validate import placement_digest, validate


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


def run_worker(implementation, benchmark, placement_output=None, *, affinity=None):
    cpu = int(os.environ['PVP_BENCHMARK_CPU'])
    os.sched_setaffinity(0, {cpu} if affinity is None else affinity)
    system_start = system_state(cpu)
    measurements = Measurements()
    process_wall_start, process_cpu_start = perf_counter(), process_time()
    process_baseline_rss = rss_bytes()
    with measurements.phase('parsing'):
        design = load_design(benchmark)
    with measurements.phase('algorithm_total'):
        result, phases = __import__(IMPLEMENTATIONS[implementation]).run(design, measurements)
    with measurements.phase('validation'):
        checks = validate(design, result)
    with measurements.phase('serialization'):
        if placement_output:
            write_placement(design, result, placement_output)
    system_end = system_state(cpu)

    values = measurements.values
    movable_cells = checks['placed_cells']
    for phase in PHASES:
        values.setdefault(f'{phase}_wall_s', phases.get(phase, 0.0))
        values.setdefault(f'{phase}_rss_exit_bytes', values['algorithm_total_rss_exit_bytes'])
        values.setdefault(f'{phase}_peak_rss_cumulative_bytes',
                          values['algorithm_total_peak_rss_cumulative_bytes'])
    kernel_wall = values['kernel_wall_s']
    algorithm_wall = sum(values[f'{phase}_wall_s'] for phase in PHASES)
    conversion_count = {
        'shared_pandas_numpy': 8, 'shared_polars_numpy': 8,
        'independent_pandas': 3, 'independent_polars': 3,
        'hybrid_pandas_numpy': 5, 'hybrid_polars_numpy': 5
    }.get(implementation, 0)
    conversion_bytes = conversion_count * movable_cells * 8
    process_peak_rss = peak_rss_bytes()
    return {
        'design': Path(benchmark).name, 'source_design': design['name'],
        'movable_cells': movable_cells, **checks, **phases, **values,
        'algorithm_phase_total_wall_s': algorithm_wall,
        'kernel_wall_s': kernel_wall,
        'backend_overhead_wall_s': max(0.0, algorithm_wall - kernel_wall),
        'algorithm_us_per_cell': algorithm_wall * 1e6 / movable_cells,
        'kernel_us_per_cell': kernel_wall * 1e6 / movable_cells,
        'conversion_count': conversion_count,
        'conversion_estimated_bytes': conversion_bytes,
        'conversion_copy_status': 'none' if not conversion_count else 'unknown',
        'process_wall_s': perf_counter() - process_wall_start,
        'process_cpu_s': process_time() - process_cpu_start,
        'process_baseline_rss_bytes': process_baseline_rss,
        'process_peak_rss_bytes': process_peak_rss,
        'process_incremental_peak_rss_bytes': max(0, process_peak_rss - process_baseline_rss),
        'peak_bytes_per_cell': max(0, process_peak_rss - process_baseline_rss) / movable_cells,
        'serialization_performed': bool(placement_output), 'cpu': cpu,
        **{f'{key}_start': value for key, value in system_start.items()},
        **{f'{key}_end': value for key, value in system_end.items()},
        '_digest': placement_digest(result)
    }


def worker_command(implementation, benchmark, placement=None):
    command = [sys.executable, str(Path(__file__)), '--worker', implementation, str(benchmark)]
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


def environment_data(identifier, benchmarks, repetitions, implementations,
                     environment, schedule, write_placements, cpu, warmup):
    packages = {}
    for package in ('numpy', 'pandas', 'polars', 'scipy'):
        packages[package] = importlib.metadata.version(package)
    return {
        'run_id': identifier, 'created_at': datetime.now(ZoneInfo('Europe/Athens')).isoformat(),
        'designs': [path.name for path in benchmarks],
        'repetitions': repetitions,
        'implementations': {name: IMPLEMENTATIONS[name] for name in implementations},
        'schedule': schedule, 'random_seed': 0,
        'benchmark_cpu': cpu, 'suite_warmup': warmup,
        'system_state_at_start': system_state(cpu),
        'write_placements': write_placements, 'command': sys.argv,
        'threads': {key: environment[key] for key in THREAD_VARIABLES},
        'python': sys.version, 'platform': platform.platform(), 'cpu_model': cpu_model(),
        'packages': packages
    }


def run_parent(benchmarks, repetitions, implementations, results, outputs,
               write_placements, cpu, warmup):
    identifier = run_id()
    raw = results / f'abacus_raw_{identifier}.csv'
    log = results / f'abacus_terminal_{identifier}.log'
    environment_path = results / f'abacus_environment_{identifier}.json'
    placement_root = outputs / identifier
    results.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(log)
    randomizer = random.Random(0)
    variants = list(implementations)
    blocks = [(benchmark, repetition) for repetition in range(1, repetitions + 1)
              for benchmark in benchmarks]
    randomizer.shuffle(blocks)
    jobs = []
    for block, (benchmark, repetition) in enumerate(blocks, 1):
        block_variants = variants.copy()
        randomizer.shuffle(block_variants)
        jobs.extend((variant, benchmark, repetition, block, position)
                    for position, variant in enumerate(block_variants, 1))
    environment = os.environ.copy()
    environment.update({variable: '1' for variable in THREAD_VARIABLES})
    environment['PVP_BENCHMARK_CPU'] = str(cpu)
    schedule = 'randomized consecutive flow/configuration blocks'
    environment_path.write_text(json.dumps(
        environment_data(identifier, benchmarks, repetitions, implementations,
                         environment, schedule, write_placements, cpu, warmup),
        indent=2
    ) + '\n')

    digests = {}
    writer = None
    try:
        if warmup:
            logger.write(f'Starting suite warm-up on CPU {cpu}')
            warmup_benchmark = next((path for path in benchmarks
                                     if path.name == 'ibm01_mpl6_placed'), benchmarks[0])
            warmup_row = execute(
                worker_command('shared_numpy', warmup_benchmark),
                environment, logger
            )
            logger.write(f"Finished suite warm-up: {warmup_row['algorithm_total_wall_s']:.3f}s")
        with raw.open('x', newline='') as result_file:
            for implementation, benchmark, repetition, block, position in jobs:
                label = f'{benchmark.name} {implementation} run {repetition}'
                logger.write(f'Starting {label}')
                placement = None
                if write_placements and repetition == 1:
                    placement = placement_root / benchmark.name / (
                        f'{benchmark.name}_abacus_{implementation}_legal.pl'
                    )
                row = execute(worker_command(implementation, benchmark, placement),
                              environment, logger)
                digest = row.pop('_digest')
                key = row['design'], repetition
                digests.setdefault(key, set()).add(digest)
                row.update(implementation=implementation, repetition=repetition,
                           block=block, block_position=position)
                if writer is None:
                    writer = csv.DictWriter(result_file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                result_file.flush()
                logger.write(f"Finished {label}: {row['algorithm_total_wall_s']:.3f}s "
                             f"candidate_checks={row['candidate_checks']}")
        failures = [key for key, values in digests.items() if len(values) != 1]
        if failures:
            raise ValueError(f'Abacus implementations differ: {failures}')
        logger.write(f'Wrote {raw}')
        logger.write(f'Wrote {environment_path}')
        logger.write(f'Wrote {log}')
    finally:
        logger.close()


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', nargs=2, metavar=('IMPLEMENTATION', 'BENCHMARK'))
    parser.add_argument('--benchmarks', type=Path, default=BENCHMARKS)
    parser.add_argument('--designs', nargs='+')
    parser.add_argument('--implementations', nargs='+', choices=IMPLEMENTATIONS,
                        default=list(IMPLEMENTATIONS))
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--outputs', type=Path, default=OUTPUTS)
    parser.add_argument('--no-write-placements', action='store_true')
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--no-warmup', action='store_true')
    parser.add_argument('--placement-output', type=Path)
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.worker:
        print(json.dumps(run_worker(*args.worker, args.placement_output)))
        return
    cpu = choose_cpu(args.cpu)
    available = {path.name: path for path in args.benchmarks.iterdir() if path.is_dir()}
    names = args.designs or sorted(available)
    missing = set(names) - set(available)
    if missing:
        raise ValueError(f'Unknown designs: {sorted(missing)}')
    run_parent([available[name] for name in names], args.repetitions,
               args.implementations, args.results, args.outputs,
               not args.no_write_placements, cpu, not args.no_warmup)


if __name__ == '__main__':
    main()
