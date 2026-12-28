from bisect import bisect_left
from itertools import chain
from math import ceil, floor
from time import perf_counter

import pandas as pd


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
    frame = pd.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    rows = design['legal_rows']
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    movable = frame.loc[~frame['fixed']].sort_values('id', kind='stable')
    cells = list(movable[['id', 'x_gp', 'y_gp', 'width', 'height']].itertuples(index=False, name=None))
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)
    start = perf_counter()
    levels = {}
    for row_index, row in enumerate(rows):
        levels.setdefault(row['y'], []).append((row_index, row))
    levels = [(y, sorted(group, key=lambda item: (item[1]['x_min'], item[1]['id'])))
              for y, group in sorted(levels.items())]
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
    for cell in sorted(cells, key=lambda item: (-item[3], item[2], item[0])):
        cell_id, x_gp, y_gp, width, height = cell
        right = bisect_left(ys, y_gp)
        if right == 0:
            nearest = 0
        elif right == len(ys):
            nearest = right - 1
        else:
            nearest = right - 1 if y_gp - ys[right - 1] <= ys[right] - y_gp else right
        selected = None
        level_order = chain((nearest,), range(nearest + 1, len(ys)), range(nearest - 1, -1, -1))
        if capacity_index is not None:
            level_order = [nearest]
            above = capacity_index.first(nearest + 1, len(levels), width)
            if above is not None:
                level_order.append(above)
            below = capacity_index.first(0, nearest, width, reverse=True)
            if below is not None:
                level_order.append(below)
        for level_index in level_order:
            candidates = sorted(levels[level_index][1], key=lambda item: (
                max(item[1]['x_min'] - x_gp, x_gp - (item[1]['x_max'] - width), 0),
                item[1]['x_min'], item[1]['id']))
            for row_index, row in candidates:
                checks += 1
                if height <= row['height'] and used[row_index] + width <= row['x_max'] - row['x_min']:
                    selected = row_index
                    break
            if selected is not None:
                break
        if selected is None:
            raise ValueError(f'No legal row for cell {int(cell_id)}')
        assigned[selected].append(cell)
        used[selected] += width
        if capacity_index is not None:
            level_index = row_level[selected]
            capacity_index.update(level_index, max(
                row['x_max'] - row['x_min'] - used[row_index]
                for row_index, row in levels[level_index][1]
            ))

    placed = []
    for row_index, row_cells in enumerate(assigned):
        row = rows[row_index]
        row_cells.sort(key=lambda cell: (cell[1], cell[0]))
        site = row['site']
        positions = []
        cursor = row['x_min']
        for cell in row_cells:
            x = row['x_min'] + floor((cell[1] - row['x_min']) / site + 0.5) * site
            x = max(x, row['x_min'])
            if x < cursor:
                x = row['x_min'] + ceil((cursor - row['x_min']) / site - 1e-12) * site
            positions.append(x)
            cursor = x + cell[3]
        if positions and positions[-1] + row_cells[-1][3] > row['x_max']:
            positions[-1] = row['x_min'] + floor(
                (row['x_max'] - row_cells[-1][3] - row['x_min']) / site + 1e-12) * site
            for position in range(len(row_cells) - 2, -1, -1):
                if positions[position] + row_cells[position][3] > positions[position + 1]:
                    positions[position] = row['x_min'] + floor(
                        (positions[position + 1] - row_cells[position][3] - row['x_min']) /
                        site + 1e-12) * site
        if positions and positions[0] < row['x_min'] - 1e-9:
            raise ValueError(f'Cells do not fit legal row {row["id"]}')
        placed.extend((cell[0], x, row['y']) for cell, x in zip(row_cells, positions))
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result_frame = pd.DataFrame(placed, columns=['id', 'x', 'y']).sort_values('id', kind='stable')
    result = {column: result_frame[column].to_numpy(copy=False) for column in result_frame}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': checks}
