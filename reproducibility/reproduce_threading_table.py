"""Reproduce the threading pilot table from the archived worker records."""

import csv
import json
import math
from collections import defaultdict

from threading_pilot import IMPLEMENTATIONS, MEMORY, PHASES, ROOT, RUNTIME, summary_rows


RUNS = ('pilot-5vu6roxt', 'pilot-bfd_n3la')
OUTPUT = ROOT / 'generated'
DESIGNS = (
    ('replace', 'adaptec2', 'Global', 'adaptec2'),
    ('abacus', 'ibm06_mpl6_placed', 'Abacus', 'ibm06'),
    ('abacus', 'adaptec3_replace_global', 'Abacus', 'adaptec3'),
)
LABELS = {'shared_numpy': 'SN', 'hybrid_pandas_numpy': 'HPa',
          'hybrid_polars_numpy': 'HPo', 'independent_polars': 'IPo'}


def load_run(path):
    metadata = json.loads((path / 'environment.json').read_text())
    with (path / 'raw.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    blocks = defaultdict(set)
    for row in rows:
        workload, design = row['workload'], row['design']
        threads = row['threads']
        key = f'{workload}/{design}', row['repetition']
        variant = row['implementation'], threads
        if variant in blocks[key] or row['affinity'] != sorted(metadata['affinity'][str(threads)]):
            raise ValueError(f'{path.name}: duplicate observation or affinity mismatch')
        blocks[key].add(variant)
        runtime = sum(row[phase] for phase in PHASES)
        memory = max(0, row['algorithm_total_peak_rss_cumulative_bytes']
                     - row['process_baseline_rss_bytes'])
        if not math.isclose(runtime, row[RUNTIME], rel_tol=1e-12) or memory != row[MEMORY]:
            raise ValueError(f'{path.name}: derived metric mismatch')
        row.update({RUNTIME: runtime, MEMORY: memory})
    expected = {
        (design, repetition): {(implementation, threads)
                               for implementation in IMPLEMENTATIONS[design.split('/')[0]]
                               for threads in (1, 4)}
        for design in metadata['designs']
        for repetition in range(1, metadata['repetitions'] + 1)
    }
    if blocks != expected or (path / 'COMPLETE').read_text().strip() != f'{len(rows)} validated runs':
        raise ValueError(f'{path.name}: incomplete pilot blocks')
    summaries = summary_rows(rows)
    with (path / 'by_design.csv').open(newline='') as stream:
        archived = list(csv.DictReader(stream))
    if [{key: str(value) for key, value in row.items()} for row in summaries] != archived:
        raise ValueError(f'{path.name}: regenerated summary differs from the archived summary')
    return summaries


def main():
    summaries = {}
    for run in RUNS:
        for row in load_run(ROOT / 'data/threading' / run):
            key = row['workload'], row['design'], row['implementation']
            if key in summaries:
                raise ValueError(f'Duplicate summary for {key}')
            summaries[key] = row
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / 'threading_pilot_table.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['workload', 'design', 'configuration', 'runtime_1_s',
                         'runtime_4_s', 'incremental_peak_rss_1_mb',
                         'incremental_peak_rss_4_mb', 'paired_speedup'])
        for workload, design, label, short_design in DESIGNS:
            for implementation in IMPLEMENTATIONS[workload]:
                row = summaries[workload, design, implementation]
                writer.writerow([
                    label, short_design, LABELS[implementation],
                    f"{row[f'one_thread_median_{RUNTIME}']:.3f}",
                    f"{row[f'four_threads_median_{RUNTIME}']:.3f}",
                    f"{row[f'one_thread_median_{MEMORY}'] / 1e6:.2f}",
                    f"{row[f'four_threads_median_{MEMORY}'] / 1e6:.2f}",
                    f"{row['median_paired_runtime_speedup']:.3f}",
                ])


if __name__ == '__main__':
    main()
