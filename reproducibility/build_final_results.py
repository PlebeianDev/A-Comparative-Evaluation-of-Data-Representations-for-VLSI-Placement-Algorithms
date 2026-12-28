import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'generated'
IMPLEMENTATIONS = {
    'shared_numpy', 'shared_pandas_numpy', 'shared_polars_numpy',
    'independent_numpy', 'independent_pandas', 'independent_polars',
    'hybrid_pandas_numpy', 'hybrid_polars_numpy'
}
COMMON_METRICS = (
    'algorithm_phase_total_wall_s', 'algorithm_total_wall_s',
    'kernel_wall_s', 'backend_overhead_wall_s',
    'construction_wall_s', 'preprocess_wall_s', 'conversion_wall_s',
    'writeback_wall_s', 'parsing_wall_s', 'validation_wall_s',
    'serialization_wall_s', 'conversion_count', 'conversion_estimated_bytes',
    'incremental_algorithm_peak_rss_bytes', 'algorithm_peak_bytes_per_cell',
    'process_incremental_peak_rss_bytes',
    'algorithm_us_per_cell', 'kernel_us_per_cell'
)
LEGALIZER_METRICS = (
    'candidate_checks', 'displacement', 'horizontal_displacement',
    'vertical_displacement', 'mean_displacement', 'max_displacement',
    'p95_displacement', 'moved_cells'
)
REPLACE_METRICS = (
    'initial_place_wall_s', 'setup_wall_s', 'optimization_total_wall_s',
    'wirelength_gradient_wall_s', 'density_gradient_wall_s',
    'position_update_wall_s', 'iterations', 'wirelength_gradient_evaluations',
    'density_fft_evaluations', 'position_updates', 'dataframe_state_updates',
    'initial_hpwl', 'hpwl', 'initial_overflow', 'overflow'
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(workload, sources, source_root):
    frames = []
    for rank, source in enumerate(sources):
        for kind in ('raw', 'environment'):
            path = source_root / source[kind]
            if digest(path) != source[f'{kind}_sha256']:
                raise ValueError(f'Checksum mismatch: {path}')
        path = source_root / source['raw']
        frame = pd.read_csv(path)
        provenance = pd.DataFrame({
            'source_run_id': path.stem.split('_raw_', 1)[1],
            'source_file': source['raw'],
            '_source_rank': rank
        }, index=frame.index)
        frames.append(pd.concat([provenance, frame], axis=1))
    result = pd.concat(frames, ignore_index=True).copy()
    result['incremental_algorithm_peak_rss_bytes'] = np.maximum(
        0, result['algorithm_total_peak_rss_cumulative_bytes']
        - result['process_baseline_rss_bytes']
    )
    result['algorithm_peak_bytes_per_cell'] = (
        result['incremental_algorithm_peak_rss_bytes'] / result['movable_cells']
    )
    phases = [
        'construction_wall_s', 'preprocess_wall_s', 'conversion_wall_s',
        'kernel_wall_s', 'writeback_wall_s'
    ]
    result['algorithm_phase_total_wall_s'] = result[phases].sum(axis=1)
    result['backend_overhead_wall_s'] = (
        result['algorithm_phase_total_wall_s'] - result['kernel_wall_s']
    )
    result['algorithm_us_per_cell'] = (
        result['algorithm_phase_total_wall_s'] * 1e6 / result['movable_cells']
    )
    if workload != 'replace':
        counts = {
            'shared_numpy': 0, 'independent_numpy': 0,
            'shared_pandas_numpy': 8, 'shared_polars_numpy': 8,
            'independent_pandas': 3, 'independent_polars': 3,
            'hybrid_pandas_numpy': 5, 'hybrid_polars_numpy': 5,
        }
        result['conversion_count'] = result['implementation'].map(counts).astype(int)
        result['conversion_estimated_bytes'] = (
            result['conversion_count'] * result['movable_cells'] * 8
        )
        result['conversion_copy_status'] = np.where(
            result['conversion_count'] == 0, 'none', 'unknown'
        )
    result = result.sort_values(
        ['design', 'implementation', '_source_rank', 'repetition']
    ).reset_index(drop=True)
    result['final_repetition'] = result.groupby(
        ['design', 'implementation']
    ).cumcount() + 1
    return result.drop(columns='_source_rank')


def validate(workload, frame):
    groups = frame.groupby(['design', 'implementation']).size()
    expected_runs = 5 if workload != 'replace' else None
    if set(frame['implementation']) != IMPLEMENTATIONS:
        raise ValueError(f'{workload}: unexpected implementation set')
    if workload == 'replace':
        expected = {('newblue4', implementation): 6 for implementation in IMPLEMENTATIONS}
        expected.update({(design, implementation): 3
                         for design in ('adaptec1', 'adaptec2', 'adaptec3', 'adaptec4')
                         for implementation in IMPLEMENTATIONS})
        if groups.to_dict() != expected:
            raise ValueError('replace: incomplete or duplicated design/configuration runs')
        if (frame['overflow'] > 0.1).any():
            raise ValueError('replace: unconverged execution selected')
    elif not (groups == expected_runs).all() or len(groups) != 80:
        raise ValueError(f'{workload}: expected 5 runs for 10 designs and 8 implementations')
    if frame.duplicated(['source_run_id', 'design', 'implementation', 'repetition']).any():
        raise ValueError(f'{workload}: duplicated source observation')
    if (frame['incremental_algorithm_peak_rss_bytes'] < 0).any():
        raise ValueError(f'{workload}: negative derived memory value')
    if workload != 'replace':
        failures = (~frame['legal'].astype(bool) |
                    (frame[['overlap_count', 'row_leak_count', 'fixed_overlap_count',
                            'site_error_count']] != 0).any(axis=1))
        if failures.any():
            raise ValueError(f'{workload}: invalid placement selected')


def summarize(workload, frame):
    metrics = COMMON_METRICS + (REPLACE_METRICS if workload == 'replace'
                                else LEGALIZER_METRICS)
    rows = []
    for (design, implementation), group in frame.groupby(
            ['design', 'implementation'], sort=True):
        for metric in metrics:
            if metric not in group:
                continue
            values = group[metric].astype(float)
            median = values.median()
            rows.append({
                'design': design, 'implementation': implementation, 'metric': metric,
                'runs': len(values), 'median': median,
                'iqr': values.quantile(0.75) - values.quantile(0.25),
                'mad': np.median(np.abs(values - median)),
                'minimum': values.min(), 'maximum': values.max(),
                'coefficient_of_variation': (
                    values.std(ddof=1) / values.mean()
                    if len(values) > 1 and values.mean() else 0.0
                )
            })
    return pd.DataFrame(rows)


def comparisons(summary):
    rows = []
    names = {
        'algorithm_phase_total_wall_s': 'runtime_speedup_vs_shared_numpy',
        'incremental_algorithm_peak_rss_bytes': 'memory_reduction_vs_shared_numpy'
    }
    for metric, comparison in names.items():
        values = summary[summary['metric'] == metric].pivot(
            index='design', columns='implementation', values='median'
        )
        ratios = values['shared_numpy'].to_numpy()[:, None] / values.to_numpy()
        ratios = pd.DataFrame(ratios, index=values.index, columns=values.columns)
        for design, row in ratios.iterrows():
            for implementation, value in row.items():
                rows.append((comparison, design, implementation, value))
        for implementation in ratios:
            rows.append((comparison, 'GEOMETRIC_MEAN', implementation,
                         float(np.exp(np.log(ratios[implementation]).mean()))))
    return pd.DataFrame(rows, columns=(
        'comparison', 'design', 'implementation', 'ratio'
    ))


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    source_root = ROOT / manifest['source_root']
    OUTPUT.mkdir(exist_ok=True)
    for workload, sources in manifest['sources'].items():
        frame = load(workload, sources, source_root)
        validate(workload, frame)
        summary = summarize(workload, frame)
        frame.to_csv(OUTPUT / f'{workload}_final_raw.csv', index=False)
        summary.to_csv(OUTPUT / f'{workload}_final_summary.csv', index=False)
        comparisons(summary).to_csv(OUTPUT / f'{workload}_final_comparisons.csv', index=False)


if __name__ == '__main__':
    main()
