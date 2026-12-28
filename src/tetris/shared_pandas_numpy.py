from time import perf_counter

import pandas as pd

from tetris_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    frame = pd.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)

    start = perf_counter()
    movable = frame.loc[~frame['fixed']].sort_values(['x_gp', 'id'], kind='stable')
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    cell_id = movable['id'].to_numpy(copy=False)
    x_gp = movable['x_gp'].to_numpy(copy=False)
    y_gp = movable['y_gp'].to_numpy(copy=False)
    width = movable['width'].to_numpy(copy=False)
    height = movable['height'].to_numpy(copy=False)
    conversion = perf_counter() - start
    if measurements: measurements.checkpoint('conversion', conversion)

    start = perf_counter()
    x_legal, y_legal, candidate_checks = legalize(
        cell_id, x_gp, y_gp, width, height, design['rows']
    )
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)

    start = perf_counter()
    result_frame = pd.DataFrame({'id': cell_id, 'x': x_legal, 'y': y_legal})
    result = {
        'id': result_frame['id'].to_numpy(copy=False),
        'x': result_frame['x'].to_numpy(copy=False),
        'y': result_frame['y'].to_numpy(copy=False)
    }
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)

    return result, {
        'construction': construction,
        'preprocess': preprocess,
        'conversion': conversion,
        'kernel': kernel,
        'writeback': writeback,
        'total': perf_counter() - total_start,
        'candidate_checks': candidate_checks
    }
