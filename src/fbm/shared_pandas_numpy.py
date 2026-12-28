from time import perf_counter

import pandas as pd

from fbm_core import legalize


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    frame = pd.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    movable = frame.loc[~frame['fixed']].sort_values('id', kind='stable')
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)
    start = perf_counter()
    values = [movable[column].to_numpy(copy=False) for column in ('id', 'x_gp', 'y_gp', 'width', 'height')]
    conversion = perf_counter() - start
    if measurements: measurements.checkpoint('conversion', conversion)
    start = perf_counter()
    x, y, checks = legalize(*values, design['legal_rows'])
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result_frame = pd.DataFrame({'id': values[0], 'x': x, 'y': y})
    result = {column: result_frame[column].to_numpy(copy=False) for column in result_frame}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': conversion,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': checks}
