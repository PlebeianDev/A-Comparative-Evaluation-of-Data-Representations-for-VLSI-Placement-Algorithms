import hashlib

import numpy as np

from engine import core_bounds


def validate(design, result, overflow, overflow_target):
    expected = np.flatnonzero(~design['fixed'])
    if not np.array_equal(result['id'], expected):
        raise ValueError('Placement does not contain every movable cell in source order')
    if not np.isfinite(result['x']).all() or not np.isfinite(result['y']).all():
        raise ValueError('Placement contains non-finite coordinates')
    width = design['width'][expected]
    height = design['height'][expected]
    x_min, x_max, y_min, y_max = core_bounds(design['rows'])
    boundary_errors = np.count_nonzero(
        (result['x'] < x_min - 1e-9) | (result['y'] < y_min - 1e-9) |
        (result['x'] + width > x_max + 1e-9) |
        (result['y'] + height > y_max + 1e-9)
    )
    if boundary_errors:
        raise ValueError(f'{boundary_errors} movable cells lie outside the core')
    return {
        'placed_cells': len(expected), 'boundary_errors': int(boundary_errors),
        'overflow_finite': bool(np.isfinite(overflow)),
        'converged': bool(overflow <= overflow_target), 'digest': placement_digest(result)
    }


def placement_digest(result):
    digest = hashlib.sha256()
    for key in ('id', 'x', 'y'):
        digest.update(np.ascontiguousarray(result[key]).tobytes())
    return digest.hexdigest()
