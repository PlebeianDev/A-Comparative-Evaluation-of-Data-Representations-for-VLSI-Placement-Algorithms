import numpy as np
import pandas as pd
import polars as pl

from engine import place as hybrid_place


def run(configuration, design, options, measurements):
    library = configuration.split('_', 1)[0]
    with measurements.phase('construction'):
        if library == 'numpy':
            table = np.rec.fromarrays(
                [np.arange(len(design['x'])), design['x'], design['y'], design['width'],
                 design['height'], design['fixed']],
                names=('id', 'x', 'y', 'width', 'height', 'fixed')
            )
        elif library == 'pandas':
            table = pd.DataFrame({
                'x': design['x'], 'y': design['y'], 'width': design['width'],
                'height': design['height'], 'fixed': design['fixed']
            }, index=pd.RangeIndex(len(design['x']), name='id'))
        else:
            table = pl.DataFrame({
                'id': pl.int_range(0, len(design['x']), eager=True),
                'x': design['x'], 'y': design['y'], 'width': design['width'],
                'height': design['height'], 'fixed': design['fixed']
            })

    with measurements.phase('preprocess'):
        if library == 'numpy':
            selected = table.id[~table.fixed]
        elif library == 'pandas':
            selected = table.index[~table['fixed']]
        else:
            selected = table.filter(~pl.col('fixed')).get_column('id')
    with measurements.phase('conversion'):
        movable = selected if library == 'numpy' else selected.to_numpy()
    conversion_count = int(library != 'numpy')
    conversion_elements = conversion_count * len(movable)
    conversion_bytes = conversion_count * movable.nbytes

    direct = configuration.endswith('_direct')
    place = hybrid_place if direct else __import__(f'independent_{library}').place
    result, phases = place(design, movable, measurements=measurements, **options)
    with measurements.phase('writeback'):
        if library == 'numpy' or direct:
            result = {key: np.asarray(value).copy() for key, value in result.items()}
        elif library == 'pandas':
            frame = pd.DataFrame(result).set_index('id', drop=False)
            result = {key: frame[key].to_numpy(copy=False) for key in frame}
        else:
            frame = pl.DataFrame(result).sort('id', maintain_order=True)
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
