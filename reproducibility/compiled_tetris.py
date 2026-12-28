"""Compare the existing list-fed Tetris kernel with a Cython build of the same source."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from representation_ablation import BENCHMARKS, MEMORY, ROOT, THREADS, check_equivalence, measure, write_csv


SOURCE = ROOT.parent / 'src/tetris/tetris_core.py'
MODULE = '_compiled_tetris_core'
DESIGNS = ('ibm06_mpl6_placed', 'adaptec1_replace_global')
ENGINES = ('python', 'cython')
TOTAL = 'algorithm_phase_total_wall_s'


def build(directory, include):
    source = directory / f'{MODULE}.py'
    source.write_bytes(SOURCE.read_bytes())
    generated = source.with_suffix('.c')
    extension = directory / f"{MODULE}{sysconfig.get_config_var('EXT_SUFFIX')}"
    translate = [sys.executable, '-m', 'cython', '-3', '-o', str(generated), str(source)]
    compile_c = [*shlex.split(sysconfig.get_config_var('LDSHARED')), '-O3', '-fPIC',
                 '-I', str(include), '-I', sysconfig.get_path('include'),
                 str(generated), '-o', str(extension)]
    start = perf_counter()
    subprocess.run(translate, check=True)
    subprocess.run(compile_c, check=True)
    elapsed = perf_counter() - start
    if not extension.is_file():
        raise ValueError(f'Compiler did not produce {extension.name}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    source.unlink()
    return {'build_wall_s': elapsed, 'translate_command': translate,
            'compile_command': compile_c,
            'source_sha256': digest}


def summarize(rows, output):
    summaries = []
    for design in sorted({row['design'] for row in rows}):
        selected = [row for row in rows if row['design'] == design]
        pairs = {}
        for row in selected:
            variants = pairs.setdefault(row['block'], {})
            if row['engine'] in variants:
                raise ValueError(f"{design}: duplicate condition in block {row['block']}")
            variants[row['engine']] = row
        if any(set(pair) != set(ENGINES) for pair in pairs.values()):
            raise ValueError(f'{design}: incomplete paired blocks')
        summary = {'design': design, 'pairs': len(pairs)}
        for metric in ('kernel_module_import_wall_s', 'kernel_wall_s', TOTAL, MEMORY):
            for engine in ENGINES:
                summary[f'{engine}_median_{metric}'] = median(
                    pair[engine][metric] for pair in pairs.values()
                )
            if metric in ('kernel_wall_s', TOTAL):
                ratios = [pair['python'][metric] / pair['cython'][metric]
                          for pair in pairs.values()]
                summary[f'{metric}_median_paired_speedup'] = median(ratios)
                summary[f'{metric}_min_paired_speedup'] = min(ratios)
                summary[f'{metric}_max_paired_speedup'] = max(ratios)
        summaries.append(summary)
    write_csv(output / 'by_design.csv', summaries)


def run(args, include):
    repetitions = 1 if args.smoke else 3
    designs = DESIGNS[:1] if args.smoke else DESIGNS
    rng = random.Random(0)
    blocks = [(design, repetition) for design in designs
              for repetition in range(1, repetitions + 1)]
    rng.shuffle(blocks)
    schedule = [
        {'block': number, 'design': design, 'repetition': repetition,
         'order': rng.sample(ENGINES, k=2)}
        for number, (design, repetition) in enumerate(blocks, 1)
    ]
    args.results.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='run-', dir=args.results))
    print(f'Results directory: {output}', flush=True)
    with tempfile.TemporaryDirectory(prefix='compiled-tetris-') as scratch:
        directory = Path(scratch)
        build_info = build(directory, include)
        metadata = {
            **build_info, 'command': sys.argv, 'python': sys.version,
            'platform': platform.platform(), 'cython': importlib.metadata.version('Cython'),
            'numpy': importlib.metadata.version('numpy'), 'cpu': args.cpu,
            'threads': THREADS, 'seed': 0, 'planned_runs': 2 * len(schedule),
            'schedule': schedule,
        }
        (output / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')
        rows, references = [], {}
        with (output / 'raw.csv').open('x', newline='') as stream:
            writer = None
            for block in schedule:
                pair = []
                for position, engine in enumerate(block['order'], 1):
                    print(f"{block['block']}/{len(blocks)} {block['design']} {engine}", flush=True)
                    command = [sys.executable, '-B', str(Path(__file__).resolve()),
                               '--worker', engine, block['design'], str(directory),
                               '--cpu', str(args.cpu)]
                    result = subprocess.run(command, env=os.environ | THREADS,
                                            capture_output=True, text=True)
                    if result.returncode:
                        raise RuntimeError(result.stderr.strip() or f'{engine} worker failed')
                    pair.append({**{k: block[k] for k in ('block', 'design', 'repetition')},
                                 'block_position': position, 'engine': engine, 'workload': 'tetris',
                                 **json.loads(result.stdout)})
                check_equivalence(pair, references)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=pair[0].keys())
                    writer.writeheader()
                writer.writerows(pair)
                stream.flush()
                rows.extend(pair)
    if len(rows) != metadata['planned_runs']:
        raise ValueError('Incomplete benchmark')
    summarize(rows, output)
    (output / 'COMPLETE').write_text(f'{len(rows)} validated runs\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=int, default=14)
    parser.add_argument('--include-dir', type=Path)
    parser.add_argument('--results', type=Path, default=ROOT / 'generated/compiled_tetris')
    parser.add_argument('--smoke', action='store_true', help='one matched pair on ibm06')
    parser.add_argument('--worker', nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0):
        parser.error(f'CPU {args.cpu} is outside the available affinity mask')
    if args.worker:
        engine, design, directory = args.worker
        if engine not in ENGINES or design not in DESIGNS:
            parser.error('unknown engine or design')
        if any(os.environ.get(key) != value for key, value in THREADS.items()):
            parser.error('worker requires single-thread environment')
        sys.path.insert(0, directory)
        module = MODULE if engine == 'cython' else 'tetris_core'
        row = measure('tetris', 'list', BENCHMARKS / design, args.cpu,
                      crossover=True, kernel_module=module)
        if row['kernel_wall_s'] <= 0 or row[TOTAL] <= 0:
            raise ValueError('Invalid worker runtime')
        print(json.dumps(row, allow_nan=False))
        return
    default_include = Path(sysconfig.get_path('include'))
    include = args.include_dir or default_include
    if not (include / 'Python.h').is_file():
        parser.error('Python development headers are missing. Install headers matching '
                     'this interpreter or point --include-dir to them.')
    run(args, include.resolve())


if __name__ == '__main__':
    main()
