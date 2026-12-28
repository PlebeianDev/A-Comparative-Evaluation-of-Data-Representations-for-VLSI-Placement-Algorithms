from bisect import bisect_left
from math import ceil, floor
from time import perf_counter

import pandas as pd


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
        if best is not None and min(left_bound, right_bound) > best[0]: break
        if left_bound <= right_bound: interval_index, left_index = left_index, left_index - 1
        else: interval_index, right_index = right_index, right_index + 1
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
    for row_index, row in enumerate(rows): levels.setdefault(row['y'], []).append((row_index, row))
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
    frame = pd.DataFrame({key: value for key, value in design['cells'].items() if key != 'name'})
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)

    start = perf_counter()
    movable = frame.loc[~frame['fixed']].sort_values(['x_gp', 'id'], kind='stable')
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)

    start = perf_counter()
    rows = design['rows']
    free = [free_intervals(row) for row in rows]
    ys, levels = row_levels(rows)
    placed = []
    candidate_checks = 0
    for cell in movable.itertuples(index=False):
        best = None
        for vertical, candidates in nearby_levels(cell.y_gp, ys, levels):
            if best is not None and vertical > best[0]: break
            for row_index, row in candidates:
                candidate_checks += 1
                if cell.height > row['height']: continue
                position = find_position(row['x_min'], row['site'], free[row_index],
                                         cell.x_gp, cell.width)
                if position is None: continue
                x, interval_index = position[1], position[2]
                choice = (abs(x - cell.x_gp) + vertical,
                          vertical, row['id'], row_index, x, interval_index)
                if best is None or choice < best: best = choice
        if best is None:
            raise ValueError(f'No legal position for cell {cell.id}')
        row_index, x, interval_index = best[3], best[4], best[5]
        placed.append((cell.id, x, rows[row_index]['y']))
        left, right = free[row_index][interval_index]
        replacement = [[left, x]] if left < x else []
        if x + cell.width < right:
            replacement.append([x + cell.width, right])
        free[row_index][interval_index:interval_index + 1] = replacement
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)

    start = perf_counter()
    result_frame = pd.DataFrame(placed, columns=['id', 'x', 'y'])
    result = {column: result_frame[column].to_numpy(copy=False) for column in result_frame}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {
        'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
        'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
        'candidate_checks': candidate_checks
    }
