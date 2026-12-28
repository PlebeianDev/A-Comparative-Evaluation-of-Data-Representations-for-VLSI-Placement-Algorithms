from time import perf_counter

import polars as pl

from tetris_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    frame = pl.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)

    start = perf_counter()
    movable = frame.filter(~pl.col('fixed')).sort(['x_gp', 'id'], maintain_order=True)
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    cell_id = movable['id'].to_numpy()
    x_gp = movable['x_gp'].to_numpy()
    y_gp = movable['y_gp'].to_numpy()
    width = movable['width'].to_numpy()
    height = movable['height'].to_numpy()
    conversion = perf_counter() - start
    if measurements: measurements.checkpoint('conversion', conversion)

    start = perf_counter()
    x_legal, y_legal, candidate_checks = legalize(
        cell_id, x_gp, y_gp, width, height, design['rows']
    )
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)

    start = perf_counter()
    result_frame = pl.DataFrame({'id': cell_id, 'x': x_legal, 'y': y_legal})
    result = {
        'id': result_frame['id'].to_numpy(),
        'x': result_frame['x'].to_numpy(),
        'y': result_frame['y'].to_numpy()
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
