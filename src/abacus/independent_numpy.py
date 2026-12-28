from bisect import bisect_left
from math import floor
from time import perf_counter

import numpy as np


def place_row(indices, x_gp, width, row):
    if sum(width[index] for index in indices) > row['x_max'] - row['x_min']:
        return None
    clusters = []
    for position, index in enumerate(indices):
        cluster = {'start': position, 'end': position + 1, 'e': 1.0,
                   'w': width[index], 'q': x_gp[index]}
        while True:
            site = row['site']
            x = row['x_min'] + floor((cluster['q'] / cluster['e'] - row['x_min']) / site + 0.5) * site
            cluster['x'] = min(max(x, row['x_min']), row['x_max'] - cluster['w'])
            if not clusters or clusters[-1]['x'] + clusters[-1]['w'] <= cluster['x']:
                clusters.append(cluster)
                break
            left = clusters.pop()
            left['q'] += cluster['q'] - cluster['e'] * left['w']
            left['e'] += cluster['e']
            left['w'] += cluster['w']
            left['end'] = cluster['end']
            cluster = left
    positions = np.empty(len(indices))
    for cluster in clusters:
        x = cluster['x']
        for position in range(cluster['start'], cluster['end']):
            positions[position] = x
            x += width[indices[position]]
    return positions


def cluster_position(cluster, row):
    return cluster_x(cluster['e'], cluster['w'], cluster['q'],
                     row['x_min'], row['x_max'], row['site'])


def cluster_x(e, width, q, x_min, x_max, site):
    x = x_min + floor((q / e - x_min) / site + 0.5) * site
    return min(max(x, x_min), x_max - width)


def add_cell(previous, position, x_gp, width, x_min, x_max, site, clusters):
    start, end, e, w, q = position, position + 1, 1.0, width, x_gp
    x = cluster_x(e, w, q, x_min, x_max, site)
    while previous >= 0 and clusters[previous][5] + clusters[previous][3] > x:
        left = clusters[previous]
        start = left[0]
        q = left[4] + q - e * left[3]
        e += left[2]
        w += left[3]
        previous = left[6]
        x = cluster_x(e, w, q, x_min, x_max, site)
    return start, end, e, w, q, x, previous


def row_positions(state, indices, width, data):
    chain = []
    while state >= 0: chain.append(state); state = data[state][6]
    for cluster_id in reversed(chain):
        cluster = data[cluster_id]
        x = cluster[5]
        for position in range(cluster[0], cluster[1]):
            index = indices[position]
            yield index, x
            x += width[index]


def row_levels(rows):
    levels = {}
    for row_index, row in enumerate(rows):
        levels.setdefault(row['y'], []).append((row_index, row))
    levels = [(y, sorted(c, key=lambda item: (item[1]['x_min'], item[1]['id'])))
              for y, c in sorted(levels.items())]
    levels = [(y, c, [row['x_min'] for _, row in c]) for y, c in levels]
    return [level[0] for level in levels], levels


def nearby_levels(y, ys, levels):
    right = bisect_left(ys, y)
    left = right - 1
    while left >= 0 or right < len(levels):
        dl = abs(ys[left] - y) if left >= 0 else float('inf')
        dr = abs(ys[right] - y) if right < len(levels) else float('inf')
        if dl <= dr:
            yield dl, levels[left][1], levels[left][2]; left -= 1
        else:
            yield dr, levels[right][1], levels[right][2]; right += 1


def nearby_rows(x, width, candidates, starts):
    right = bisect_left(starts, x)
    left = right - 1
    while left >= 0 or right < len(candidates):
        if left >= 0:
            row = candidates[left][1]
            dl = max(row['x_min'] - x, x - (row['x_max'] - width), 0)
        else: dl = float('inf')
        if right < len(candidates):
            row = candidates[right][1]
            dr = max(row['x_min'] - x, x - (row['x_max'] - width), 0)
        else: dr = float('inf')
        if dl <= dr:
            yield dl, candidates[left]; left -= 1
        else:
            yield dr, candidates[right]; right += 1


def run(design, measurements=None):
    total_start = perf_counter()
    start = perf_counter()
    source = design['cells']
    values = [np.asarray(source[key]) for key in ('id', 'x_gp', 'y_gp', 'width', 'height')]
    fixed = np.asarray(source['fixed'])
    construction = perf_counter() - start
    if measurements: measurements.checkpoint('construction', construction)
    start = perf_counter()
    movable = ~fixed
    order = np.lexsort((values[0][movable], values[1][movable]))
    cell_id, x_gp, y_gp, width, height = (value[movable][order] for value in values)
    preprocess = perf_counter() - start
    if measurements: measurements.checkpoint('preprocess', preprocess)
    start = perf_counter()
    rows = design['legal_rows']
    assigned = [[] for _ in rows]
    states = [-1 for _ in rows]
    clusters = [[] for _ in rows]
    used_width = [0.0 for _ in rows]
    ys, levels = row_levels(rows)
    candidate_checks = 0
    for index in range(len(cell_id)):
        cell_x, cell_y = x_gp[index], y_gp[index]
        cell_width, cell_height = width[index], height[index]
        best = None
        best_state = None
        for vertical, candidates, starts in nearby_levels(cell_y, ys, levels):
            if best is not None and vertical > best[0]:
                break
            for horizontal, (row_index, row) in nearby_rows(cell_x, cell_width, candidates, starts):
                if best is not None and vertical + horizontal > best[0]: break
                row_x_min, row_x_max = row['x_min'], row['x_max']
                if cell_height > row['height']: continue
                candidate_checks += 1
                if used_width[row_index] + cell_width > row_x_max - row_x_min: continue
                state = add_cell(states[row_index], len(assigned[row_index]),
                                 cell_x, cell_width, row_x_min, row_x_max,
                                 row['site'], clusters[row_index])
                x = state[5] + state[3] - cell_width
                choice = (abs(x - cell_x) + vertical,
                          vertical, row['id'], row_index)
                if best is None or choice < best: best, best_state = choice, state
        if best is None:
            raise ValueError(f'No legal position for cell {int(cell_id[index])}')
        assigned[best[3]].append(index)
        row_clusters = clusters[best[3]]
        del row_clusters[best_state[6] + 1:]
        state_id = len(row_clusters)
        row_clusters.append(best_state)
        states[best[3]] = state_id
        used_width[best[3]] += cell_width
    x_legal, y_legal = np.empty(len(cell_id)), np.empty(len(cell_id))
    for row_index, indices in enumerate(assigned):
        if not indices:
            continue
        for index, x in row_positions(states[row_index], indices, width,
                                      clusters[row_index]):
            x_legal[index], y_legal[index] = x, rows[row_index]['y']
    kernel = perf_counter() - start
    if measurements: measurements.checkpoint('kernel', kernel)
    start = perf_counter()
    result = {'id': cell_id.copy(), 'x': x_legal, 'y': y_legal}
    writeback = perf_counter() - start
    if measurements: measurements.checkpoint('writeback', writeback)
    return result, {'construction': construction, 'preprocess': preprocess, 'conversion': 0.0,
                    'kernel': kernel, 'writeback': writeback, 'total': perf_counter() - total_start,
                    'candidate_checks': candidate_checks}
