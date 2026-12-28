from bisect import bisect_left
from math import ceil, floor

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


def snap_nearest(x, row):
    site = row['site']
    return row['x_min'] + floor((x - row['x_min']) / site + 0.5) * site


def snap_up(x, row):
    site = row['site']
    return row['x_min'] + ceil((x - row['x_min']) / site - 1e-12) * site


def snap_down(x, row):
    site = row['site']
    return row['x_min'] + floor((x - row['x_min']) / site + 1e-12) * site


def row_levels(rows):
    levels = {}
    for row_index, row in enumerate(rows):
        levels.setdefault(row['y'], []).append((row_index, row))
    levels = [
        (y, sorted(candidates, key=lambda item: (item[1]['x_min'], item[1]['id'])))
        for y, candidates in sorted(levels.items())
    ]
    return [(y, candidates, [row['x_min'] for _, row in candidates])
            for y, candidates in levels]


def fbm_levels(y, ys):
    right = bisect_left(ys, y)
    if right == 0:
        nearest = 0
    elif right == len(ys):
        nearest = right - 1
    else:
        nearest = right - 1 if y - ys[right - 1] <= ys[right] - y else right
    yield nearest
    yield from range(nearest + 1, len(ys))
    yield from range(nearest - 1, -1, -1)


def horizontal_distance(x, width, row):
    return max(row['x_min'] - x, x - (row['x_max'] - width), 0)


def nearby_rows(x, width, candidates, starts):
    right = bisect_left(starts, x)
    left = right - 1
    while left >= 0 or right < len(candidates):
        left_distance = (horizontal_distance(x, width, candidates[left][1])
                         if left >= 0 else float('inf'))
        right_distance = (horizontal_distance(x, width, candidates[right][1])
                          if right < len(candidates) else float('inf'))
        if left_distance <= right_distance:
            yield candidates[left]
            left -= 1
        else:
            yield candidates[right]
            right += 1


def assign_rows(cell_id, x_gp, y_gp, width, height, rows):
    levels = row_levels(rows)
    ys = [level[0] for level in levels]
    used = [0.0] * len(rows)
    assigned = [[] for _ in rows]
    row_level = [0] * len(rows)
    for level_index, level in enumerate(levels):
        for row_index, _ in level[1]:
            row_level[row_index] = level_index
    capacity_index = None
    if len(rows) > 2 * len(levels):
        capacities = [max(row['x_max'] - row['x_min'] for _, row in level[1])
                      for level in levels]
        capacity_index = CapacityIndex(capacities)
    checks = 0
    order = sorted(range(len(cell_id)), key=lambda i: (-width[i], y_gp[i], cell_id[i]))

    for index in order:
        selected = None
        level_order = fbm_levels(y_gp[index], ys)
        if capacity_index is not None:
            nearest = next(level_order)
            level_order = [nearest]
            above = capacity_index.first(nearest + 1, len(levels), width[index])
            if above is not None:
                level_order.append(above)
            below = capacity_index.first(0, nearest, width[index], reverse=True)
            if below is not None:
                level_order.append(below)
        for level_index in level_order:
            level = levels[level_index]
            for row_index, row in nearby_rows(x_gp[index], width[index], level[1], level[2]):
                checks += 1
                capacity = row['x_max'] - row['x_min']
                if height[index] <= row['height'] and used[row_index] + width[index] <= capacity:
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
    return assigned, checks


def place_row(indices, cell_id, x_gp, width, row):
    indices.sort(key=lambda index: (x_gp[index], cell_id[index]))
    positions = []
    cursor = row['x_min']
    for index in indices:
        x = max(snap_nearest(x_gp[index], row), row['x_min'])
        x = snap_up(cursor, row) if x < cursor else x
        positions.append(x)
        cursor = x + width[index]

    if positions and positions[-1] + width[indices[-1]] > row['x_max']:
        positions[-1] = snap_down(row['x_max'] - width[indices[-1]], row)
        for position in range(len(indices) - 2, -1, -1):
            right = positions[position + 1]
            if positions[position] + width[indices[position]] > right:
                positions[position] = snap_down(right - width[indices[position]], row)
    if positions and positions[0] < row['x_min'] - 1e-9:
        raise ValueError(f'Cells do not fit legal row {row["id"]}')
    return positions


def legalize(cell_id, x_gp, y_gp, width, height, rows):
    assigned, candidate_checks = assign_rows(cell_id, x_gp, y_gp, width, height, rows)
    x_legal = np.empty(len(cell_id))
    y_legal = np.empty(len(cell_id))
    for row_index, indices in enumerate(assigned):
        positions = place_row(indices, cell_id, x_gp, width, rows[row_index])
        for index, x in zip(indices, positions):
            x_legal[index] = x
            y_legal[index] = rows[row_index]['y']
    return x_legal, y_legal, candidate_checks
