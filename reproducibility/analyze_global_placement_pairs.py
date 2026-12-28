"""Compare placement runtimes within randomized repetition blocks."""

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from scipy.stats import t


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'generated'
BASELINE = 'shared_numpy'
HYBRIDS = ('hybrid_pandas_numpy', 'hybrid_polars_numpy')
LEGALIZER_PAIRS = {
    'tetris': ('hybrid_polars_numpy', 'independent_polars'),
    'abacus': ('independent_polars', 'hybrid_polars_numpy'),
    'fbm': ('hybrid_pandas_numpy', 'hybrid_polars_numpy'),
}


def load_blocks(workload='replace'):
    with (OUTPUT / f'{workload}_final_raw.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    runs = defaultdict(list)
    for row in rows:
        runs[row['source_run_id']].append(row)

    manifest = json.loads((ROOT / 'manifest.json').read_text())
    blocks = {}
    for source in manifest['sources'][workload]:
        path = ROOT / manifest['source_root'] / source['environment']
        environment = json.loads(path.read_text())
        run_id = environment['run_id']
        schedule = [
            (design, repetition)
            for repetition in range(1, environment['repetitions'] + 1)
            for design in environment['designs']
        ]
        randomizer = random.Random(environment['random_seed'])
        randomizer.shuffle(schedule)

        observed = defaultdict(list)
        for row in runs.pop(run_id):
            observed[int(row['block'])].append(row)
        if set(observed) != set(range(1, len(schedule) + 1)):
            raise ValueError(f'{run_id}: unexpected block identifiers')
        for block, (design, repetition) in enumerate(schedule, 1):
            implementations = list(environment['implementations'])
            randomizer.shuffle(implementations)
            selected = sorted(observed[block], key=lambda row: int(row['block_position']))
            actual = [
                (row['design'], int(row['repetition']), row['implementation'], int(row['block_position']))
                for row in selected
            ]
            expected = [
                (design, repetition, implementation, position)
                for position, implementation in enumerate(implementations, 1)
            ]
            if actual != expected:
                raise ValueError(f'{run_id}, block {block}: observations do not match schedule')
            times = {
                row['implementation']: float(row['algorithm_phase_total_wall_s'])
                for row in selected
            }
            if any(not math.isfinite(value) or value <= 0 for value in times.values()):
                raise ValueError(f'{run_id}, block {block}: invalid runtime')
            blocks[run_id, design, block] = times
    expected_runs, expected_blocks = (144, 21) if workload == 'replace' else (400, 50)
    if runs or len(rows) != expected_runs or len(blocks) != expected_blocks:
        raise ValueError(f'{workload}: expected {expected_runs} runs across {expected_blocks} blocks')
    return blocks


def compare(blocks, reference, comparison):
    log_ratios = defaultdict(list)
    times = defaultdict(list)
    for (_, design, _), block in blocks.items():
        for implementation in (reference, comparison):
            if implementation in block:
                times[design, implementation].append(block[implementation])
        if reference in block and comparison in block:
            log_ratios[design].append(math.log(block[reference] / block[comparison]))

    designs = sorted({design for _, design, _ in blocks})
    if any(len(log_ratios[design]) < 2 for design in designs):
        raise ValueError(f'{reference} vs {comparison}: fewer than two pairs for a design')
    estimate = statistics.mean(statistics.mean(log_ratios[design]) for design in designs)
    variances = [
        statistics.variance(log_ratios[design]) / len(log_ratios[design])
        for design in designs
    ]
    variance = sum(variances)
    margin = 0.0
    if variance:
        degrees = variance ** 2 / sum(
            value ** 2 / (len(log_ratios[design]) - 1)
            for value, design in zip(variances, designs)
        )
        margin = t.ppf(0.975, degrees) * math.sqrt(variance) / len(designs)
    median_ratio = statistics.geometric_mean(
        statistics.median(times[design, reference])
        / statistics.median(times[design, comparison])
        for design in designs
    )
    return {
        'designs': ', '.join(designs),
        'pairs': sum(len(values) for values in log_ratios.values()),
        'paired_speedup_percent': 100 * math.expm1(estimate),
        'ci95_lower_percent': 100 * math.expm1(estimate - margin),
        'ci95_upper_percent': 100 * math.expm1(estimate + margin),
        'ratio_of_medians_geomean': median_ratio,
    }


def write_results(filename, rows):
    with (OUTPUT / filename).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    blocks = load_blocks()
    complete = {key: block for key, block in blocks.items() if len(block) == 8}
    if len(complete) != 15:
        raise ValueError('Expected 15 complete blocks')
    without_newblue = {key: block for key, block in blocks.items() if key[1] != 'newblue4'}
    implementations = sorted({implementation for block in complete.values() for implementation in block})
    comparisons = [(BASELINE, implementation) for implementation in implementations if implementation != BASELINE]
    comparisons.append(HYBRIDS)
    rows = []
    for reference, comparison in comparisons:
        selections = [('all_designs', blocks), ('without_newblue4', without_newblue)]
        if (reference, comparison) == HYBRIDS:
            selections.append(('complete_blocks_only', complete))
        for selection, selected in selections:
            rows.append({
                'selection': selection, 'reference': reference, 'comparison': comparison,
                **compare(selected, reference, comparison)
            })
    write_results('global_placement_paired_analysis.csv', rows)

    rows = []
    for workload, (reference, comparison) in LEGALIZER_PAIRS.items():
        blocks = load_blocks(workload)
        if any(len(block) != 8 for block in blocks.values()):
            raise ValueError(f'{workload}: incomplete legalization block')
        result = compare(blocks, reference, comparison)
        if result['pairs'] != 50:
            raise ValueError(f'{workload}: expected 50 matched pairs')
        rows.append({'workload': workload, 'reference': reference,
                     'comparison': comparison, **result})
    write_results('legalization_paired_analysis.csv', rows)


if __name__ == '__main__':
    main()
