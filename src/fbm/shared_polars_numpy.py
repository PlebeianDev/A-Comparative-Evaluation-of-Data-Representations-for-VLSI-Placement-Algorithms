from time import perf_counter

import polars as pl

from fbm_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    frame = pl.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    movable = frame.filter(~pl.col('fixed')).sort('id', maintain_order=True)
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)
    start = perf_counter()
    values = [movable[column].to_numpy() for column in ('id', 'x_gp', 'y_gp', 'width', 'height')]
    conversion = perf_counter() - start
    if measurements: measurements.checkpoint('conversion', conversion)
    start = perf_counter()
    x, y, checks = legalize(*values, design['legal_rows'])
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result_frame = pl.DataFrame({'id': values[0], 'x': x, 'y': y})
    result = {column: result_frame[column].to_numpy() for column in result_frame.columns}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': conversion,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': checks}
