from bisect import bisect_left
from itertools import chain
from math import ceil, floor
from time import perf_counter

import numpy as np


class CapacityIndex:
    def __init__(self, values):
        size = 1
        while size < len(values):
            size *= 2
        self.size = size
        self.tree = [0.0] * (2 * size)
        self.tree[size:size + len(values)] = values
        for index in range(size - 1, 0, -1):
            self.tree[index] = max(self.tree[2 * index], self.tree[2 * index + 1])

    def update(self, position, value):
        index = self.size + position
        self.tree[index] = value
        while index > 1:
            index //= 2
            self.tree[index] = max(self.tree[2 * index], self.tree[2 * index + 1])

    def first(self, left, right, required, reverse=False, index=1, low=0, high=None):
        high = self.size if high is None else high
        if right <= low or high <= left or self.tree[index] < required:
            return None
        if high - low == 1:
            return low
        middle = (low + high) // 2
        children = ((2 * index + 1, middle, high), (2 * index, low, middle)) if reverse else (
            (2 * index, low, middle), (2 * index + 1, middle, high))
        for child, child_low, child_high in children:
            found = self.first(left, right, required, reverse, child, child_low, child_high)
            if found is not None:
                return found
        return None


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    cells = design['cells']
    values = [np.asarray(cells[column]) for column in ('id', 'x_gp', 'y_gp', 'width', 'height')]
    fixed = np.asarray(cells['fixed'], dtype=np.bool_)
    rows = design['legal_rows']
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    order = np.argsort(values[0][~fixed], kind='stable')
    cell_id, x_gp, y_gp, width, height = [value[~fixed][order] for value in values]
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    levels = {}
    for row_index, row in enumerate(rows):
        levels.setdefault(row['y'], []).append((row_index, row))
    levels = [(y, sorted(group, key=lambda item: (item[1]['x_min'], item[1]['id'])))
              for y, group in sorted(levels.items())]
    levels = [(y, group, [row['x_min'] for _, row in group]) for y, group in levels]
    ys = [level[0] for level in levels]
    assigned = [[] for _ in rows]
    used = [0.0] * len(rows)
    row_level = [0] * len(rows)
    for level_index, level in enumerate(levels):
        for row_index, _ in level[1]:
            row_level[row_index] = level_index
    capacity_index = None
    if len(rows) > 2 * len(levels):
        capacity_index = CapacityIndex([
            max(row['x_max'] - row['x_min'] for _, row in level[1]) for level in levels
        ])
    checks = 0
    priority = sorted(range(len(cell_id)), key=lambda i: (-width[i], y_gp[i], cell_id[i]))
    for index in priority:
        right = bisect_left(ys, y_gp[index])
        if right == 0:
            nearest = 0
        elif right == len(ys):
            nearest = right - 1
        else:
            nearest = right - 1 if y_gp[index] - ys[right - 1] <= ys[right] - y_gp[index] else right
        level_order = chain((nearest,), range(nearest + 1, len(ys)),
                            range(nearest - 1, -1, -1))
        if capacity_index is not None:
            level_order = [nearest]
            above = capacity_index.first(nearest + 1, len(levels), width[index])
            if above is not None:
                level_order.append(above)
            below = capacity_index.first(0, nearest, width[index], reverse=True)
            if below is not None:
                level_order.append(below)
        selected = None
        for level_index in level_order:
            group = levels[level_index][1]
            candidates = sorted(group, key=lambda item: (
                max(item[1]['x_min'] - x_gp[index],
                    x_gp[index] - (item[1]['x_max'] - width[index]), 0),
                item[1]['x_min'], item[1]['id'])) if len(group) > 1 else group
            for row_index, row in candidates:
                checks += 1
                if (height[index] <= row['height'] and
                        used[row_index] + width[index] <= row['x_max'] - row['x_min']):
                    selected = row_index
                    break
            if selected is not None:
                break
        if selected is None:
            raise ValueError(f'No legal row for cell {int(cell_id[index])}')
        assigned[selected].append(index)
        used[selected] += width[index]
        if capacity_index is not None:
            level_index = row_level[selected]
            capacity_index.update(level_index, max(
                row['x_max'] - row['x_min'] - used[row_index]
                for row_index, row in levels[level_index][1]
            ))

    x_legal = np.empty(len(cell_id))
    y_legal = np.empty(len(cell_id))
    for row_index, indices in enumerate(assigned):
        row = rows[row_index]
        indices.sort(key=lambda index: (x_gp[index], cell_id[index]))
        site = row['site']
        positions = []
        cursor = row['x_min']
        for index in indices:
            x = row['x_min'] + floor((x_gp[index] - row['x_min']) / site + 0.5) * site
            x = max(x, row['x_min'])
            if x < cursor:
                x = row['x_min'] + ceil((cursor - row['x_min']) / site - 1e-12) * site
            positions.append(x)
            cursor = x + width[index]
        if positions and positions[-1] + width[indices[-1]] > row['x_max']:
            positions[-1] = row['x_min'] + floor(
                (row['x_max'] - width[indices[-1]] - row['x_min']) / site + 1e-12) * site
            for position in range(len(indices) - 2, -1, -1):
                if positions[position] + width[indices[position]] > positions[position + 1]:
                    positions[position] = row['x_min'] + floor(
                        (positions[position + 1] - width[indices[position]] - row['x_min']) /
                        site + 1e-12) * site
        if positions and positions[0] < row['x_min'] - 1e-9:
            raise ValueError(f'Cells do not fit legal row {row["id"]}')
        for index, x in zip(indices, positions):
            x_legal[index], y_legal[index] = x, row['y']
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result = {'id': cell_id.copy(), 'x': x_legal.copy(), 'y': y_legal.copy()}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': checks}
