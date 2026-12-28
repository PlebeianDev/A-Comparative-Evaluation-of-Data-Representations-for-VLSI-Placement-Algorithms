from math import ceil, floor
from pathlib import Path


def merge_intervals(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def split_rows(rows):
    legal_rows = []
    for row in rows:
        cursor = row['x_min']
        for left, right in row['blocked'] + [[row['x_max'], row['x_max']]]:
            x_min = row['x_min'] + ceil((cursor - row['x_min']) / row['site']) * row['site']
            x_max = row['x_min'] + floor((left - row['x_min']) / row['site']) * row['site']
            if x_min < x_max:
                legal_rows.append({
                    'id': len(legal_rows), 'source_id': row['id'], 'y': row['y'],
                    'height': row['height'], 'site': row['site'],
                    'x_min': x_min, 'x_max': x_max
                })
            cursor = right
    return legal_rows


def load_design(directory):
    directory = Path(directory)
    aux = next(directory.glob('*.aux'), None)
    if aux is None:
        raise FileNotFoundError(f'No .aux file in {directory}')
    name = aux.stem
    cells = read_cells(directory / f'{name}.nodes', directory / f'{name}.pl')
    rows = read_rows(directory / f'{name}.scl')
    fixed = zip(cells['x_gp'], cells['y_gp'], cells['width'], cells['height'], cells['fixed'])
    fixed = [cell for cell in fixed if cell[4]]
    for row in rows:
        top = row['y'] + row['height']
        intervals = [[max(x, row['x_min']), min(x + width, row['x_max'])]
                     for x, y, width, height, _ in fixed
                     if y < top and y + height > row['y']]
        row['blocked'] = merge_intervals([item for item in intervals if item[0] < item[1]])
    return {'name': name, 'directory': directory, 'cells': cells, 'rows': rows,
            'legal_rows': split_rows(rows)}


def read_cells(nodes_path, placement_path):
    placement = {}
    with placement_path.open() as stream:
        for line in stream:
            parts = line.replace(':', ' ').split()
            if len(parts) >= 3 and not parts[0].startswith(('#', 'UCLA')):
                placement[parts[0]] = (float(parts[1]), float(parts[2]))
    cells = {key: [] for key in ('id', 'name', 'x_gp', 'y_gp', 'width', 'height', 'fixed')}
    with nodes_path.open() as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 3 or parts[0] in ('UCLA', 'NumNodes', 'NumTerminals') or parts[0].startswith('#'):
                continue
            if parts[0] not in placement:
                raise ValueError(f'{placement_path} is missing cell {parts[0]}')
            x, y = placement[parts[0]]
            cells['id'].append(len(cells['id']))
            cells['name'].append(parts[0])
            cells['x_gp'].append(x)
            cells['y_gp'].append(y)
            cells['width'].append(float(parts[1]))
            cells['height'].append(float(parts[2]))
            cells['fixed'].append(any(part.startswith('terminal') for part in parts[3:]))
    return cells


def read_rows(path):
    rows, current = [], None
    with path.open() as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'CoreRow':
                current = {}
            elif current is not None and parts[0] in ('Coordinate', 'Height', 'Sitespacing'):
                current[parts[0].lower()] = float(parts[2])
            elif current is not None and parts[0] == 'SubrowOrigin':
                x_min, sites = float(parts[2]), int(parts[5])
                rows.append({'id': len(rows), 'y': current['coordinate'],
                             'height': current['height'], 'site': current['sitespacing'],
                             'x_min': x_min, 'x_max': x_min + sites * current['sitespacing'],
                             'blocked': []})
    if not rows:
        raise ValueError(f'No rows in {path}')
    return sorted(rows, key=lambda row: (row['y'], row['id']))
