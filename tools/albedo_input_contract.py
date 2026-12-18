"""Read-only validation shared by the Albedo exporter and local recovery tool."""
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

AGES = list(range(1000, 20001, 500))


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def relative_path(value):
    if not isinstance(value, str) or '\\' in value or ':' in value:
        raise ValueError(f'Unsafe input path: {value}')
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or not path.parts or '..' in path.parts:
        raise ValueError(f'Unsafe input path: {value}')
    return value


def within(root, value):
    root = Path(root).resolve()
    path = (root / relative_path(value)).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'Input escaped its source directory: {value}')
    return path


def check_grid(actual, expected):
    if any(actual[key] != expected[key] for key in ('width', 'height', 'crs')):
        raise ValueError('Input grid dimensions or CRS differ')
    a, b = actual['transform'], expected['transform']
    if len(a) < 6 or len(b) < 6 or any(not math.isfinite(float(x)) for x in a[:6]+b[:6]):
        raise ValueError('Invalid raster transform')
    if any(abs(x-y) > 1e-9 for x, y in zip(a[:6], b[:6])):
        raise ValueError('Input grid transform differs')


def validate_ice(data, expected):
    if data['policy'] != expected['ice_policy'] or data['source_name'] != expected['ice_source_name']:
        raise ValueError('Ice source name or policy differs from the original engine')
    if not re.fullmatch('[0-9a-f]{64}', data['source_sha256']):
        raise ValueError('Invalid original ICEM source digest')
    if data['water_mask_sha256'] != expected['water_sha256']:
        raise ValueError('Ice was prepared with a different water mask')
    check_grid(data['grid'], expected['grid'])
    base = {key: data[key] for key in ('policy', 'source_sha256', 'source_name', 'grid', 'water_mask_sha256')}
    if data['source_id'] != identity(base) or data['mask_id'] != identity({k: v for k, v in data.items() if k != 'mask_id'}):
        raise ValueError('Ice source/manifest identity seal differs')
    entries = []
    for age in AGES:
        entry = data['masks'].get(str(age))
        if not entry or entry['source_index'] != (26100-age)//100:
            raise ValueError(f'Missing or wrong dynamic-ice layer at {age} BP')
        relative_path(entry['file'])
        if not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Invalid ice-mask digest')
        entries.append((age, entry))
    if len({item['file'] for _, item in entries}) != len(AGES):
        raise ValueError('Requested ice ages do not have distinct cached filenames')
    return entries


def validate_folds(folds, expected, geometry):
    reference = expected['fold_reference']
    if len(folds) != 3 or geometry.geometry_id(folds[1]) != reference['fold_01_geometry_sha256']:
        raise ValueError('Middle fold does not match the archived original geometry')
    universes, tests, validation = [], [], set()
    for fold in folds:
        geometry.validate_geometry(fold)
        check_grid(fold, expected['grid'])
        if fold['tile_size'] != 256 or fold['buffer_pixels'] != reference['buffer_pixels']:
            raise ValueError('Original fold tile/buffer policy differs')
        held = {tuple(t['window']) for t in fold['tiles'] if t['split'] == 'validation'}
        test = {tuple(t['window']) for t in fold['tiles'] if t['split'] == 'test'}
        if not held or not test or validation & held:
            raise ValueError('Empty/repeated validation or test areas')
        validation |= held
        tests.append(test)
        universes.append({tuple(t['window']) for t in fold['tiles']})
    if any(t != tests[0] for t in tests) or any(t != universes[0] for t in universes):
        raise ValueError('Folds differ in permanent test areas or tile universe')
