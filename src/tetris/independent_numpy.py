from bisect import bisect_left
from math import ceil, floor
from time import perf_counter

import numpy as np


def free_intervals(row):
    intervals, cursor = [], row['x_min']
    for left, right in row['blocked'] + [[row['x_max'], row['x_max']]]:
        if cursor < left:
            intervals.append([cursor, left])
        cursor = max(cursor, right)
    return intervals


def find_position(origin, site, intervals, x_gp, width):
    best = None
    right_index = bisect_left(intervals, [x_gp])
    left_index = right_index - 1
    nearest = origin + floor((x_gp - origin) / site + 0.5) * site
    while left_index >= 0 or right_index < len(intervals):
        left_bound = max(0, x_gp - (intervals[left_index][1] - width)) if left_index >= 0 else float('inf')
        right_bound = max(0, intervals[right_index][0] - x_gp) if right_index < len(intervals) else float('inf')
        if best is not None and min(left_bound, right_bound) > best[0]:
            break
        if left_bound <= right_bound:
            interval_index, left_index = left_index, left_index - 1
        else:
            interval_index, right_index = right_index, right_index + 1
        left, right = intervals[interval_index]
        x_min = origin + ceil((left - origin) / site) * site
        x_max = origin + floor((right - width - origin) / site) * site
        if x_min > x_max:
            continue
        x = min(max(nearest, x_min), x_max)
        choice = (abs(x - x_gp), x, interval_index)
        if best is None or choice < best: best = choice
    return best


def row_levels(rows):
    levels = {}
    for row_index, row in enumerate(rows):
        levels.setdefault(row['y'], []).append((row_index, row))
    levels = sorted(levels.items())
    return [level[0] for level in levels], levels


def nearby_levels(y, ys, levels):
    right = bisect_left(ys, y)
    left = right - 1
    while left >= 0 or right < len(levels):
        dl = abs(ys[left] - y) if left >= 0 else float('inf')
        dr = abs(ys[right] - y) if right < len(levels) else float('inf')
        distance, groups = min(dl, dr), []
        if dl == distance: groups.append(levels[left][1]); left -= 1
        if dr == distance: groups.append(levels[right][1]); right += 1
        yield distance, groups[0] if len(groups) == 1 else sorted(groups[0] + groups[1], key=lambda item: item[1]['id'])


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    cells = design['cells']
    cell_id = np.asarray(cells['id'], dtype=np.int64)
    x_gp = np.asarray(cells['x_gp'], dtype=np.float64)
    y_gp = np.asarray(cells['y_gp'], dtype=np.float64)
    width = np.asarray(cells['width'], dtype=np.float64)
    height = np.asarray(cells['height'], dtype=np.float64)
    fixed = np.asarray(cells['fixed'], dtype=np.bool_)
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)

    start = perf_counter()
    movable = ~fixed
    order = np.lexsort((cell_id[movable], x_gp[movable]))
    cell_id, x_gp, y_gp, width, height = (
        values[movable][order] for values in (cell_id, x_gp, y_gp, width, height)
    )
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    rows = design['rows']
    free = [free_intervals(row) for row in rows]
    ys, levels = row_levels(rows)
    x_legal = np.empty(len(cell_id))
    y_legal = np.empty(len(cell_id))
    candidate_checks = 0
    for index in range(len(cell_id)):
        cell_x, cell_y = x_gp[index], y_gp[index]
        cell_width, cell_height = width[index], height[index]
        best = None
        for vertical, candidates in nearby_levels(cell_y, ys, levels):
            if best is not None and vertical > best[0]: break
            for row_index, row in candidates:
                candidate_checks += 1
                if cell_height > row['height']: continue
                position = find_position(row['x_min'], row['site'], free[row_index],
                                         cell_x, cell_width)
                if position is None: continue
                x, interval_index = position[1], position[2]
                choice = (abs(x - cell_x) + vertical,
                          vertical, row['id'], row_index, x, interval_index)
                if best is None or choice < best: best = choice
        if best is None:
            raise ValueError(f'No legal position for cell {int(cell_id[index])}')
        row_index, x, interval_index = best[3], best[4], best[5]
        x_legal[index], y_legal[index] = x, rows[row_index]['y']
        left, right = free[row_index][interval_index]
        replacement = [[left, x]] if left < x else []
        if x + cell_width < right:
            replacement.append([x + cell_width, right])
        free[row_index][interval_index:interval_index + 1] = replacement
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)

    start = perf_counter()
    result = {'id': cell_id.copy(), 'x': x_legal, 'y': y_legal}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {
        'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
        'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
        'candidate_checks': candidate_checks
    }
