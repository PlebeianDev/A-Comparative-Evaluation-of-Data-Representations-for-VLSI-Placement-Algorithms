from pathlib import Path

import numpy as np


TARGET_DENSITY = {
    'adaptec1': 1.0, 'adaptec2': 1.0, 'adaptec3': 1.0,
    'adaptec4': 1.0, 'newblue4': 0.5
}


def load_design(directory):
    directory = Path(directory)
    aux = next(directory.glob('*.aux'), None)
    if aux is None:
        raise FileNotFoundError(f'No .aux file in {directory}')
    name = aux.stem
    names, width, height, fixed = read_nodes(directory / f'{name}.nodes')
    name_to_id = {cell_name: cell_id for cell_id, cell_name in enumerate(names)}
    x, y, orientation = read_placement(directory / f'{name}.pl', name_to_id)
    rows = read_rows(directory / f'{name}.scl')
    net_ptr, pin_cell, pin_offset_x, pin_offset_y = read_nets(
        directory / f'{name}.nets', name_to_id
    )
    return {
        'name': name, 'directory': directory, 'names': names,
        'id': np.arange(len(names), dtype=np.int64),
        'x': x, 'y': y, 'width': width, 'height': height, 'fixed': fixed,
        'orientation': orientation, 'rows': rows, 'net_ptr': net_ptr,
        'pin_cell': pin_cell, 'pin_offset_x': pin_offset_x,
        'pin_offset_y': pin_offset_y,
        'target_density': TARGET_DENSITY.get(name, 1.0)
    }


def read_nodes(path):
    names, width, height, fixed = [], [], [], []
    with path.open() as stream:
        for line in stream:
            if line.lstrip().startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 3 or parts[0] in ('UCLA', 'NumNodes', 'NumTerminals'):
                continue
            names.append(parts[0])
            width.append(float(parts[1]))
            height.append(float(parts[2]))
            fixed.append(any(part.startswith('terminal') for part in parts[3:]))
    return (np.asarray(names), np.asarray(width), np.asarray(height),
            np.asarray(fixed, dtype=np.bool_))


def read_placement(path, name_to_id):
    count = len(name_to_id)
    x = np.empty(count)
    y = np.empty(count)
    orientation = np.full(count, 'N', dtype='<U8')
    seen = np.zeros(count, dtype=np.bool_)
    with path.open() as stream:
        for line in stream:
            parts = line.replace(':', ' ').split()
            if len(parts) < 3 or parts[0] not in name_to_id:
                continue
            index = name_to_id[parts[0]]
            x[index], y[index] = float(parts[1]), float(parts[2])
            if len(parts) > 3 and not parts[3].startswith('/'):
                orientation[index] = parts[3]
            seen[index] = True
    if not seen.all():
        raise ValueError(f'{path} is missing {np.count_nonzero(~seen)} cells')
    return x, y, orientation


def read_rows(path):
    rows = []
    current = None
    with path.open() as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == 'CoreRow':
                current = {}
            elif current is not None and parts[0] in ('Coordinate', 'Height', 'Sitewidth', 'Sitespacing'):
                current[parts[0].lower()] = float(parts[2])
            elif current is not None and parts[0] == 'SubrowOrigin':
                current['x_min'] = float(parts[2])
                current['sites'] = int(parts[5])
            elif parts[0] == 'End' and current is not None:
                current['x_max'] = current['x_min'] + current['sites'] * current['sitespacing']
                rows.append(current)
                current = None
    if not rows:
        raise ValueError(f'No rows in {path}')
    return rows


def read_nets(path, name_to_id):
    net_count = pin_count = None
    with path.open() as stream:
        for line in stream:
            parts = line.split()
            if len(parts) >= 3 and parts[0] == 'NumNets':
                net_count = int(parts[2])
            elif len(parts) >= 3 and parts[0] == 'NumPins':
                pin_count = int(parts[2])
            if net_count is not None and pin_count is not None:
                break
    if net_count is None or pin_count is None:
        raise ValueError(f'Missing net counts in {path}')

    net_ptr = np.empty(net_count + 1, dtype=np.int64)
    pin_cell = np.empty(pin_count, dtype=np.int32)
    offset_x = np.zeros(pin_count)
    offset_y = np.zeros(pin_count)
    net = pin = 0
    with path.open() as stream:
        for line in stream:
            parts = line.replace(':', ' ').split()
            if not parts:
                continue
            if parts[0] == 'NetDegree':
                net_ptr[net] = pin
                net += 1
            elif net and parts[0] in name_to_id:
                pin_cell[pin] = name_to_id[parts[0]]
                if len(parts) >= 4:
                    offset_x[pin], offset_y[pin] = float(parts[-2]), float(parts[-1])
                pin += 1
    net_ptr[net] = pin
    if net != net_count or pin != pin_count:
        raise ValueError(f'Expected {net_count} nets/{pin_count} pins, read {net}/{pin}')
    return net_ptr, pin_cell, offset_x, offset_y
