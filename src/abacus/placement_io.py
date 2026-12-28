from pathlib import Path


def write_placement(design, result, output):
    output = Path(output)
    source = design['directory'] / f"{design['name']}.pl"
    if output.resolve() == source.resolve():
        raise ValueError('Refusing to overwrite the original placement')
    names = design['cells']['name']
    coordinates = {names[int(cell_id)]: (x, y)
                   for cell_id, x, y in zip(result['id'], result['x'], result['y'])}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    with source.open() as source_file, temporary.open('w') as target:
        for line in source_file:
            parts = line.replace(':', ' ').split()
            if len(parts) < 3 or parts[0] not in coordinates:
                target.write(line)
                continue
            x, y = coordinates[parts[0]]
            suffix = line[line.index(':'):] if ':' in line else ': N\n'
            target.write(f'{parts[0]}\t{x:.6f}\t{y:.6f}\t{suffix}')
    temporary.replace(output)
    return output
