import numpy as np
import pandas as pd
import polars as pl

from engine import place


COLUMNS = ('id', 'x', 'y', 'width', 'height', 'fixed')


def run(configuration, design, options, measurements):
    library = configuration.split('_', 1)[0]
    with measurements.phase('construction'):
        if library == 'numpy':
            table = {key: np.asarray(design[key]) for key in COLUMNS}
        elif library == 'pandas':
            table = pd.DataFrame({key: design[key] for key in COLUMNS})
        else:
            table = pl.DataFrame({key: design[key] for key in COLUMNS})

    with measurements.phase('preprocess'):
        if library == 'numpy':
            selected = table['id'][~table['fixed']]
        elif library == 'pandas':
            selected = table.loc[~table['fixed'], 'id']
        else:
            selected = table.filter(~pl.col('fixed')).get_column('id')

    with measurements.phase('conversion'):
        movable = selected if library == 'numpy' else selected.to_numpy()
    conversion_count = int(library != 'numpy')
    conversion_elements = conversion_count * len(movable)
    conversion_bytes = conversion_count * movable.nbytes

    result, phases = place(design, movable, measurements=measurements, **options)
    direct = configuration.endswith('_direct')
    with measurements.phase('writeback'):
        if library == 'numpy' or direct:
            result = {key: np.asarray(value).copy() for key, value in result.items()}
        elif library == 'pandas':
            frame = pd.DataFrame(result)
            result = {key: frame[key].to_numpy(copy=False) for key in frame}
        else:
            frame = pl.DataFrame(result)
            result = {key: frame[key].to_numpy() for key in frame.columns}
    if library != 'numpy' and not direct:
        conversion_count += len(result)
        conversion_elements += sum(len(value) for value in result.values())
        conversion_bytes += sum(value.nbytes for value in result.values())
    return result, phases | {
        'conversion_count': conversion_count,
        'conversion_elements': conversion_elements,
        'conversion_estimated_bytes': conversion_bytes,
        'conversion_copy_status': 'none' if not conversion_count else 'unknown'
    }
