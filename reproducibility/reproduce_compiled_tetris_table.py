"""Reproduce Table 11 from the archived Cython Tetris pilot."""

import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

from compiled_tetris import DESIGNS, ENGINES, MEMORY, ROOT, SOURCE, TOTAL, summarize
from representation_ablation import PHASES, check_equivalence, write_csv


DATA = ROOT / 'data/compiled_tetris/run-k5akhcaz'


def main():
    metadata = json.loads((DATA / 'environment.json').read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != metadata['source_sha256']:
        raise ValueError('Bundled Tetris source differs from the pilot source')
    with (DATA / 'raw.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    schedule = metadata['schedule']
    expected = [(block['block'], block['design'], block['repetition'], position, engine)
                for block in schedule for position, engine in enumerate(block['order'], 1)]
    observed = [(int(row['block']), row['design'], int(row['repetition']),
                 int(row['block_position']), row['engine']) for row in rows]
    if (observed != expected or len(rows) != metadata['planned_runs'] or len(rows) != 12
            or {(block['design'], block['repetition']) for block in schedule}
            != {(design, repetition) for design in DESIGNS for repetition in range(1, 4)}
            or (DATA / 'COMPLETE').read_text().strip() != '12 validated runs'):
        raise ValueError('Pilot runs do not match the recorded schedule')

    for row in rows:
        total = sum(float(row[f'{phase}_wall_s']) for phase in PHASES)
        rss = max(0, int(row['algorithm_total_peak_rss_cumulative_bytes'])
                  - int(row['process_baseline_rss_bytes']))
        if (not math.isclose(total, float(row[TOTAL]), rel_tol=1e-12)
                or rss != int(row[MEMORY]) or int(row['cpu']) != metadata['cpu']
                or row['workload'] != 'tetris'
                or not row['prepared_input_digest'] or not row['placement_digest']):
            raise ValueError(f'Invalid measurement in block {row["block"]}')
        row.update({TOTAL: total, MEMORY: rss, 'legal': row['legal'] == 'True'})
        for field in ('kernel_wall_s', 'kernel_module_import_wall_s'):
            row[field] = float(row[field])
        for field in ('overlap_count', 'fixed_overlap_count', 'row_leak_count', 'site_error_count'):
            row[field] = int(row[field])
    check_equivalence(rows, {})

    with tempfile.TemporaryDirectory() as directory:
        summarize(rows, Path(directory))
        summary = (Path(directory) / 'by_design.csv').read_bytes()
    if summary != (DATA / 'by_design.csv').read_bytes():
        raise ValueError('Recomputed summary differs from the archived summary')

    by_design = {row['design']: row for row in csv.DictReader(summary.decode().splitlines())}
    table = []
    for design in DESIGNS:
        summary_row = by_design[design]
        for engine in ENGINES:
            table.append({
                'design': design.split('_', 1)[0],
                'kernel_version': 'Python' if engine == 'python' else 'Cython',
                'kernel_time_s': f'{float(summary_row[f"{engine}_median_kernel_wall_s"]):.3f}',
                'algorithm_time_s': f'{float(summary_row[f"{engine}_median_{TOTAL}"]):.3f}',
                'peak_rss_increment_mb': f'{float(summary_row[f"{engine}_median_{MEMORY}"]) / 1e6:.2f}',
            })
    output = ROOT / 'generated/compiled_tetris_table.csv'
    output.parent.mkdir(exist_ok=True)
    write_csv(output, table)
    print(f'Verified 12 runs and reproduced Table 11 at {output}')


if __name__ == '__main__':
    main()
