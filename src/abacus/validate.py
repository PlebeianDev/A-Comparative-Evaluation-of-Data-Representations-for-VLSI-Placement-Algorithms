from hashlib import sha256
from heapq import heappop, heappush

import numpy as np


def validate(design, result):
    cells = design['cells']
    movable = {cell_id for cell_id, fixed in zip(cells['id'], cells['fixed']) if not fixed}
    result_ids = [int(cell_id) for cell_id in result['id']]
    if len(result_ids) != len(set(result_ids)) or set(result_ids) != movable:
        raise ValueError('Placement has missing or duplicate movable cells')

    cell_data = {
        cell_id: (width, height, x_gp, y_gp)
        for cell_id, width, height, x_gp, y_gp in zip(
            cells['id'], cells['width'], cells['height'], cells['x_gp'], cells['y_gp']
        )
    }
    rows = {row['y']: row for row in design['rows']}
    placed = {row_y: [] for row_y in rows}
    horizontal = []
    vertical = []
    counts = {'overlap_count': 0, 'row_leak_count': 0,
              'fixed_overlap_count': 0, 'site_error_count': 0}
    examples = []

    for cell_id, x, y in zip(result_ids, result['x'], result['y']):
        width, height, x_gp, y_gp = cell_data[cell_id]
        horizontal.append(abs(x - x_gp))
        vertical.append(abs(y - y_gp))
        if y not in rows:
            counts['row_leak_count'] += 1
            examples.append(f'cell {cell_id} is not aligned to a row')
            continue
        row = rows[y]
        if (x < row['x_min'] or x + width > row['x_max'] or
                y < row['y'] or y + height > row['y'] + row['height']):
            counts['row_leak_count'] += 1
            examples.append(f'cell {cell_id} leaks outside row {row["id"]}')
        sites = (x - row['x_min']) / row['site']
        if not np.isclose(sites, round(sites)):
            counts['site_error_count'] += 1
            examples.append(f'cell {cell_id} is not site aligned')
        for left, right in row['blocked']:
            if x < right and x + width > left:
                counts['fixed_overlap_count'] += 1
                examples.append(f'cell {cell_id} overlaps a fixed object')
                break
        placed[y].append((x, x + width, cell_id))

    for row_cells in placed.values():
        row_cells.sort()
        active = []
        for left, right, cell_id in row_cells:
            while active and active[0][0] <= left:
                heappop(active)
            if active:
                counts['overlap_count'] += len(active)
                examples.append(f'cell {cell_id} overlaps {len(active)} movable cell(s)')
            heappush(active, (right, cell_id))

    if any(counts.values()):
        raise ValueError(f'Invalid placement: {counts}; examples: {examples[:5]}')

    horizontal = np.asarray(horizontal)
    vertical = np.asarray(vertical)
    displacement = horizontal + vertical
    return {
        'legal': True,
        **counts,
        'displacement': float(displacement.sum()),
        'horizontal_displacement': float(horizontal.sum()),
        'vertical_displacement': float(vertical.sum()),
        'mean_displacement': float(displacement.mean()),
        'max_displacement': float(displacement.max()),
        'p95_displacement': float(np.percentile(displacement, 95)),
        'moved_cells': int(np.count_nonzero(displacement)),
        'placed_cells': len(result_ids)
    }


def placement_digest(result):
    order = np.argsort(result['id'])
    values = np.column_stack((result['id'][order], result['x'][order], result['y'][order]))
    return sha256(values.astype(np.float64).tobytes()).hexdigest()
