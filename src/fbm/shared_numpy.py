from time import perf_counter

import numpy as np

from fbm_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    cells = design['cells']
    values = [np.asarray(cells[column]) for column in ('id', 'x_gp', 'y_gp', 'width', 'height')]
    fixed = np.asarray(cells['fixed'], dtype=np.bool_)
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    order = np.argsort(values[0][~fixed], kind='stable')
    values = [value[~fixed][order] for value in values]
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)
    start = perf_counter()
    x, y, checks = legalize(*values, design['legal_rows'])
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result = {'id': values[0].copy(), 'x': x.copy(), 'y': y.copy()}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': checks}
