import tempfile
import unittest
from pathlib import Path

from benchmark import (BENCHMARKS, IMPLEMENTATIONS, THREAD_VARIABLES, choose_cpu,
                       environment_data)
from placement_io import write_placement
from prepare import split_rows
from validate import placement_digest, validate


def small_design(directory=None):
    design = {
        'name': 'small', 'directory': Path(directory) if directory else Path('.'),
        'cells': {
            'id': [0, 1, 2], 'name': ['a', 'b', 'macro'],
            'x_gp': [0.0, 2.0, 4.0], 'y_gp': [0.0, 0.0, 0.0],
            'width': [3.0, 3.0, 2.0], 'height': [10.0, 10.0, 10.0],
            'fixed': [False, False, True]
        },
        'rows': [
            {'id': 0, 'y': 0.0, 'height': 10.0, 'site': 1.0,
             'x_min': 0.0, 'x_max': 12.0, 'blocked': [[4.0, 6.0]]},
            {'id': 1, 'y': 10.0, 'height': 10.0, 'site': 1.0,
             'x_min': 0.0, 'x_max': 12.0, 'blocked': []}
        ]
    }
    design['legal_rows'] = split_rows(design['rows'])
    return design


class AbacusExperimentTest(unittest.TestCase):
    def test_repository_defaults_and_environment_metadata(self):
        cpu = choose_cpu()
        environment = {key: '1' for key in THREAD_VARIABLES}
        metadata = environment_data(
            'test', [BENCHMARKS / 'ibm01_mpl6_placed'], 1, ['shared_numpy'],
            environment, 'test', False, cpu, False
        )
        self.assertTrue(BENCHMARKS.is_dir())
        self.assertNotIn('pyarrow', metadata['packages'])

    def test_all_implementations_are_exact_and_legal(self):
        design = small_design()
        digests = set()
        for module in IMPLEMENTATIONS.values():
            result, phases = __import__(module).run(design)
            self.assertTrue(validate(design, result)['legal'])
            self.assertEqual(4.0, validate(design, result)['displacement'])
            self.assertGreater(phases['candidate_checks'], 0)
            digests.add(placement_digest(result))
        self.assertEqual(1, len(digests))

    def test_serialization_does_not_replace_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'small.pl'
            source.write_text('a 0 0 : N\nb 2 0 : N\nmacro 4 0 : N /FIXED\n')
            design = small_design(root)
            output = root / 'output.pl'
            write_placement(design, {'id': [0, 1], 'x': [0.0, 6.0], 'y': [0.0, 0.0]}, output)
            self.assertEqual('a 0 0 : N\nb 2 0 : N\nmacro 4 0 : N /FIXED\n', source.read_text())
            self.assertIn('b\t6.000000\t0.000000', output.read_text())

    def test_selected_cpu_is_available(self):
        self.assertIsInstance(choose_cpu(), int)


if __name__ == '__main__':
    unittest.main()
