import unittest
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import backend_specific
import benchmark
import controlled
from benchmark import (BENCHMARKS, THREAD_VARIABLES, choose_cpu,
                       environment_data)
from measurements import Measurements
from validate import placement_digest, validate


def small_design():
    return {
        'name': 'small', 'directory': Path('.'),
        'names': np.asarray(['a', 'b', 'c', 'd', 'left', 'right']),
        'id': np.arange(6), 'x': np.asarray([0., 0., 0., 0., 0., 90.]),
        'y': np.asarray([0., 0., 0., 0., 45., 45.]),
        'width': np.asarray([10., 10., 10., 10., 1., 1.]),
        'height': np.asarray([10., 10., 10., 10., 1., 1.]),
        'fixed': np.asarray([False, False, False, False, True, True]),
        'orientation': np.asarray(['N'] * 6),
        'rows': [{'coordinate': 0., 'height': 100., 'sitewidth': 1.,
                  'sitespacing': 1., 'x_min': 0., 'x_max': 100., 'sites': 100}],
        'net_ptr': np.asarray([0, 3, 6]),
        'pin_cell': np.asarray([0, 1, 4, 2, 3, 5], dtype=np.int32),
        'pin_offset_x': np.zeros(6), 'pin_offset_y': np.zeros(6),
        'target_density': 0.5
    }


class ReplaceExperimentTest(unittest.TestCase):
    def test_worker_records_one_consistent_peak(self):
        cpu = choose_cpu()
        options = dict(max_iterations=25, overflow_target=1.0,
                       grid_count=16, initial_iterations=10, density_scale=100.0)
        with patch.object(benchmark, 'load_design', return_value=small_design()), \
                patch.object(benchmark.os, 'sched_setaffinity'), \
                patch.dict(os.environ, {'PVP_BENCHMARK_CPU': str(cpu)}):
            row = benchmark.run_worker('controlled', 'numpy', Path('.'), options)
        self.assertEqual(
            row['process_incremental_peak_rss_bytes'],
            max(0, row['process_peak_rss_bytes'] - row['process_baseline_rss_bytes'])
        )

    def test_repository_defaults_and_environment_metadata(self):
        cpu = choose_cpu()
        environment = {key: '1' for key in THREAD_VARIABLES}
        metadata = environment_data(
            'test', [BENCHMARKS / 'adaptec1'], 1, {}, ['shared_numpy'],
            environment, 'test', False, cpu, False
        )
        self.assertTrue(BENCHMARKS.is_dir())
        self.assertNotIn('pyarrow', metadata['packages'])

    def test_selected_cpu_is_available(self):
        self.assertIn(choose_cpu(), os.sched_getaffinity(0))

    def test_all_configurations_are_valid_and_shared_paths_are_equivalent(self):
        design = small_design()
        options = dict(max_iterations=25, overflow_target=0.1,
                       grid_count=16, initial_iterations=10, density_scale=100.0)
        exact_results = []
        implementations = (
            (controlled, 'numpy'), (controlled, 'pandas_numpy'),
            (controlled, 'polars_numpy'), (backend_specific, 'numpy'),
            (backend_specific, 'pandas_numpy'), (backend_specific, 'polars_numpy'),
            (backend_specific, 'pandas_direct'), (backend_specific, 'polars_direct')
        )
        for index, (flow, configuration) in enumerate(implementations):
            result, phases = flow.run(configuration, design, options, Measurements())
            validate(design, result, phases['overflow'], 1.0)
            if index not in (4, 5):
                exact_results.append((result, phases))
        self.assertEqual(1, len({placement_digest(result) for result, _ in exact_results}))
        reference, reference_phases = exact_results[0]
        for result, phases in exact_results:
            np.testing.assert_allclose(result['x'], reference['x'], rtol=1e-12, atol=1e-9)
            np.testing.assert_allclose(result['y'], reference['y'], rtol=1e-12, atol=1e-9)
            self.assertAlmostEqual(reference_phases['hpwl'], phases['hpwl'], places=9)
            self.assertAlmostEqual(reference_phases['overflow'], phases['overflow'], places=12)


if __name__ == '__main__':
    unittest.main()
