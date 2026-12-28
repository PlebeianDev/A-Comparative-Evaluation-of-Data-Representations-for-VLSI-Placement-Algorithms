from time import perf_counter

import numpy as np

from tetris_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    cells = design['cells']
    cell_id = np.asarray(cells['id'], dtype=np.int64)
    x_gp = np.asarray(cells['x_gp'], dtype=np.float64)
    y_gp = np.asarray(cells['y_gp'], dtype=np.float64)
    width = np.asarray(cells['width'], dtype=np.float64)
    height = np.asarray(cells['height'], dtype=np.float64)
    fixed = np.asarray(cells['fixed'], dtype=np.bool_)
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)

    start = perf_counter()
    movable = ~fixed
    order = np.lexsort((cell_id[movable], x_gp[movable]))
    cell_id = cell_id[movable][order]
    x_gp = x_gp[movable][order]
    y_gp = y_gp[movable][order]
    width = width[movable][order]
    height = height[movable][order]
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    x_legal, y_legal, candidate_checks = legalize(
        cell_id, x_gp, y_gp, width, height, design['rows']
    )
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)

    start = perf_counter()
    result = {'id': cell_id.copy(), 'x': x_legal.copy(), 'y': y_legal.copy()}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)

    return result, {
        'construction': construction,
        'preprocess': preprocess,
        'conversion': 0.0,
        'kernel': kernel,
        'writeback': writeback,
        'total': perf_counter() - total_start,
        'candidate_checks': candidate_checks
    }
