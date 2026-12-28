"""Reproduce the input ablation and Abacus crossover tables from archived runs."""

import csv
import json
import math
import tempfile
from pathlib import Path

from representation_ablation import (
    MEMORY, MEMORY_DELTA, METRICS, PHASES, ROOT, check_equivalence,
    summarize, summarize_crossover,
)


DATA = ROOT / 'data/controlled_legalizers'
OUTPUT = ROOT / 'generated'
RUNS = ('run-9roowll5', 'run-ylzvmlie', 'run-34bk32tu')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def load_run(name):
    path = DATA / name
    metadata = json.loads((path / 'environment.json').read_text())
    rows = read_csv(path / 'raw.csv')
    expected = [(b['block'], b['workload'], b['design'], b['repetition'], i, variant)
                for b in metadata['schedule'] for i, variant in enumerate(b['order'], 1)]
    observed = []
    for row in rows:
        variant = f'{row["preparation"]}_{row["variant"]}' if 'preparation' in row else row['variant']
        observed.append((int(row['block']), row['workload'], row['design'],
                         int(row['repetition']), int(row['block_position']), variant))
        for field in set(METRICS) | {f'{phase}_wall_s' for phase in PHASES}:
            row[field] = float(row[field])
        row['legal'] = row['legal'] == 'True'
        for field in ('overlap_count', 'fixed_overlap_count', 'row_leak_count', 'site_error_count'):
            row[field] = int(row[field])
        total = sum(row[f'{phase}_wall_s'] for phase in PHASES)
        if not math.isclose(total, row['algorithm_phase_total_wall_s'], rel_tol=1e-12):
            raise ValueError(f'{name}: phase total differs from recorded runtime')
        if MEMORY in row:
            increment = max(0, int(row['algorithm_total_peak_rss_cumulative_bytes'])
                            - int(row['process_baseline_rss_bytes']))
            if increment != int(row[MEMORY]):
                raise ValueError(f'{name}: RSS increment differs from recorded value')
            row[MEMORY] = increment
    if observed != expected or len(rows) != metadata['planned_runs']:
        raise ValueError(f'{name}: measurements do not match the recorded schedule')
    if (path / 'COMPLETE').read_text().strip() != f'{len(rows)} validated runs':
        raise ValueError(f'{name}: missing or inconsistent completion record')
    check_equivalence(rows, {})
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)
        summaries = {}
        for name in RUNS:
            rows = load_run(name)
            target = temporary / name
            target.mkdir()
            if 'preparation' in rows[0]:
                summarize_crossover(rows, target)
                summary = 'by_design.csv'
            else:
                summarize(rows, target)
                summary = 'by_workload.csv'
            for file in target.glob('*.csv'):
                if read_csv(file) != read_csv(DATA / name / file.name):
                    raise ValueError(f'{name}: regenerated {file.name} differs from archive')
            summaries[name] = read_csv(target / summary)

    ablation = {row['workload']: row for row in summaries['run-ylzvmlie']}
    table = []
    for workload in ('tetris', 'abacus', 'fbm'):
        row = ablation[workload]
        result = {'legalizer': workload.upper() if workload == 'fbm' else workload.title()}
        for field in METRICS[1:]:
            result[f'{field}_speedup'] = f"{float(row[f'{field}_geomean_speedup']):.3f}"
        result['rss_increase_mb'] = f"{float(row[f'median_design_{MEMORY_DELTA}']) / 1e6:.2f}"
        table.append(result)
    write_results('legalizer_input_ablation.csv', table)

    crossover = {(r['design'], r['preparation'], r['variant']): r
                 for r in summaries['run-34bk32tu']}
    table = []
    for design, short in (('ibm06_mpl6_placed', 'ibm06'),
                          ('adaptec3_replace_global', 'adaptec3')):
        for library, label in (('numpy', 'NumPy'), ('pandas', 'Pandas'), ('polars', 'Polars')):
            result = {'design': short, 'preparation': label}
            pair = [crossover[design, library, variant] for variant in ('array', 'list')]
            for variant, row in zip(('array', 'list'), pair):
                result[f'{variant}_runtime_s'] = f"{float(row['median_algorithm_phase_total_wall_s']):.3f}"
            for variant, row in zip(('array', 'list'), pair):
                result[f'{variant}_rss_mb'] = f"{float(row[f'median_{MEMORY}']) / 1e6:.2f}"
            table.append(result)
    write_results('abacus_preparation_crossover.csv', table)


def write_results(name, table):
    with (OUTPUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


if __name__ == '__main__':
    main()
