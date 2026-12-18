"""Prepare/audit and apply Natural Earth freshwater overlays to copied maps.

No work occurs on import. `plan` creates only land/label-ice masks and an audit;
`apply` writes separately named copies after checking frozen inputs. Neither
command accesses Slurm, training checkpoints, confidence maps or model code.
"""
import argparse
import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from label_ice_policy import RULE as LABEL_ICE_RULE, build_label_ice

SCRIPT = Path(__file__).resolve()
WORKSPACE = SCRIPT.parent.parent
DEFAULT_INPUT = WORKSPACE / 'predictions/sequential_BD'
DEFAULT_WATER = WORKSPACE / 'pure-legacy-10000-bundle/inputs/paleo/modern/water_mask.tif'
DEFAULT_ZIP = WORKSPACE / 'predictions/water_postprocessing/source/ne_50m_land.zip'
DEFAULT_OUTPUT = WORKSPACE / 'predictions/sequential_BD_ice_water_NE50m'
DEFAULT_LABELS = Path(r'\\dmawi.de\potsdam\data\isipd\bioing\user\lschild\landcover_recon\pixel_flow_code\landcoverchange_redo\observer_labels')
AGES = list(range(1000, 20001, 500))
SOURCE_URL = 'https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/50m/physical/ne_50m_land.zip'
POLICY = {
    'id': 'natural_earth_50m_land_envelope_and_label_ice_v2',
    'source': 'ne_50m_land', 'scale': '1:50,000,000; NOT 50-metre resolution',
    'rasterization': 'pixel center; all_touched=False; exact original prediction grid',
    'land_domain': 'polygon exteriors, with interior rings filled to include inland-lake holes',
    'water_candidates': 'registered original water_mask.tif == 1 only',
    'freshwater': 'water candidate inside Natural Earth land domain, excluding prescribed ice',
    'ocean': 'water candidate outside Natural Earth land domain, excluding prescribed ice',
    'ice_rule': 'original prescribed ice OR age-specific raw-label ice majority',
    'label_ice_rule': LABEL_ICE_RULE,
    'label_ice_observation_mask': 'include prescribed label ice regardless of observation-mask value',
    'precedence': 'expanded prescribed ice 220; freshwater 210; ocean 255; original model land',
    'coastline': 'static modern Natural Earth boundary at every age; no palaeoshoreline inference',
    'confidence': 'no confidence file produced or modified; imposed water has no model probability',
    'feedback': 'display/export copies only; never used as sequential training feedback',
    'evaluation': 'label-assisted presentation layer; retain original validation scores; do not score imposed label ice as independent prediction',
    'schedule': 'explicit manual postprocessing of a frozen completed-map export; includes an explicitly selected available subset',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def receipt(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def check(item):
    path = Path(item['path']).resolve(strict=True)
    if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
        raise ValueError(f'Frozen input changed: {path}')
    return path


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(path)


def aligned(a, b):
    import numpy as np
    if ((a.width, a.height, a.crs) != (b.width, b.height, b.crs)
            or not np.allclose(tuple(a.transform), tuple(b.transform), atol=1e-9, rtol=0)):
        raise ValueError(f'Grid mismatch: {a.name} / {b.name}')


def safe_relative(value):
    rel = PurePosixPath(value)
    if rel.is_absolute() or '..' in rel.parts or '\\' in value or ':' in value:
        raise ValueError('Unsafe relative map filename')
    if len(rel.parts) != 2 or rel.parts[0] not in ('B', 'D') or rel.suffix.lower() != '.tif':
        raise ValueError('Expected a prediction in a flat B/ or D/ directory')
    return rel


def output_path(root, relative):
    target = root / str(safe_relative(relative))
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError('Output path escaped through a directory link')
    return target


def exterior_polygons(geom):
    """Use continental/island outer boundaries so lake holes are terrestrial.

    This does NOT create water: only the original water raster selects water.
    """
    if geom['type'] == 'Polygon':
        polygons = [geom['coordinates']]
    elif geom['type'] == 'MultiPolygon':
        polygons = geom['coordinates']
    else:
        raise ValueError(f'Expected polygon geometry, got {geom["type"]}')
    for rings in polygons:
        if not rings or len(rings[0]) < 4:
            raise ValueError('Empty or invalid land polygon')
        yield {'type': 'Polygon', 'coordinates': [rings[0]]}


def make_land_domain(archive, reference, target):
    import fiona
    import numpy as np
    import rasterio as rio
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    with zipfile.ZipFile(archive) as source:
        members = source.namelist()
        matches = [n for n in members if PurePosixPath(n).name == 'ne_50m_land.shp']
        if len(matches) != 1:
            raise ValueError('ZIP must contain exactly one ne_50m_land.shp')
        member = matches[0]
        if PurePosixPath(member).is_absolute() or '..' in PurePosixPath(member).parts:
            raise ValueError('Unsafe shapefile member')
        for suffix in ['.shx', '.dbf', '.prj']:
            if str(PurePosixPath(member).with_suffix(suffix)) not in members:
                raise ValueError(f'Missing shapefile companion {suffix}')
        versions = [n for n in members if n.lower().endswith('.version.txt')]
        version = {n: source.read(n).decode('utf-8-sig').strip() for n in versions}
    geometries = []
    holes = features = 0
    vsi = f'/vsizip/{Path(archive).resolve().as_posix()}/{member}'
    with fiona.open(vsi) as source:
        crs = source.crs_wkt or source.crs
        if not crs:
            raise ValueError('Shapefile CRS must be defined')
        for feature in source:
            if feature['geometry'] is None:
                raise ValueError('Empty source geometry')
            geom = dict(feature['geometry'])
            rings = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
            holes += sum(max(0, len(p) - 1) for p in rings)
            transformed = transform_geom(crs, reference.crs, geom)
            geometries.extend(exterior_polygons(transformed))
            features += 1
    if not geometries:
        raise ValueError('No land polygons found')
    mask = rasterize(geometries, out_shape=(reference.height, reference.width),
                     transform=reference.transform, fill=0, default_value=1,
                     all_touched=False, dtype='uint8')
    if not np.any(mask) or np.all(mask):
        raise ValueError('Land-domain mask is constant on the map grid')
    profile = reference.profile.copy()
    profile.update(driver='GTiff', count=1, dtype='uint8', nodata=None,
                   compress='deflate', tiled=True, blockxsize=256, blockysize=256)
    with rio.open(target, 'w', **profile) as dst:
        dst.write(mask, 1)
        dst.update_tags(policy=POLICY['id'],source='Natural Earth ne_50m_land',
                        holes_policy=POLICY['land_domain'],all_touched='false')
    return {'features': features, 'exterior_polygons': len(geometries),
            'interior_rings_filled': holes, 'version_files': version}


def correct_block(prediction, water, domain, label_ice=None):
    import numpy as np
    if not np.isin(water, [0, 1]).all() or not np.isin(domain, [0, 1]).all():
        raise ValueError('Water/domain masks must contain only 0 and 1')
    original_ice = prediction == 220
    if label_ice is None:
        label_ice = np.zeros(prediction.shape, dtype=bool)
    if label_ice.shape != prediction.shape or not np.isin(label_ice, [0, 1]).all():
        raise ValueError('Label ice mask must be aligned, binary and known')
    ice = original_ice | label_ice.astype(bool)
    candidate = water == 1
    # Require ORIGINAL inference output, not an already modified copy.
    if np.any(candidate & ~original_ice & (prediction != 255)):
        raise ValueError('Original masked water must be 255, except ice 220')
    if np.any(~candidate & ~original_ice & (prediction == 255)):
        raise ValueError('Unexpected missing prediction on modelled land')
    fresh = candidate & (domain == 1) & ~ice
    ocean = candidate & (domain == 0) & ~ice
    result = prediction.copy()
    result[fresh] = 210
    result[ocean] = 255
    result[ice] = 220
    counts = {'freshwater_pixels_written_210': int(fresh.sum()),
              'ocean_pixels_255': int(ocean.sum()), 'preserved_ice_pixels_220': int(original_ice.sum()),
              'final_ice_pixels_220': int(ice.sum()),
              'label_ice_added_pixels': int((label_ice.astype(bool) & ~original_ice).sum()),
              'label_ice_added_land_pixels': int((label_ice.astype(bool) & ~original_ice & ~candidate).sum()),
              'label_ice_added_water_pixels': int((label_ice.astype(bool) & ~original_ice & candidate).sum()),
              'unchanged_model_land_pixels': int((~candidate & ~ice).sum()),
              'changed_pixels': int((prediction != result).sum())}
    return result, counts


def inspect_map(path, water, domain, label_ice):
    import rasterio as rio
    counts = {}
    with rio.open(path) as src:
        aligned(src, water); aligned(src, domain); aligned(src, label_ice)
        if src.count != 1 or src.dtypes[0] != 'uint8' or src.nodata != 255:
            raise ValueError('Expected original single-band uint8 prediction with nodata 255')
        for _, win in src.block_windows(1):
            _, row = correct_block(src.read(1, window=win), water.read(1, window=win), domain.read(1, window=win), label_ice.read(1, window=win))
            for key, value in row.items():
                counts[key] = counts.get(key, 0) + value
    return counts


def prepare_label_age(age, labels_root, output, reference):
    import rasterio as rio
    folder = labels_root / f'LCov_{age}'
    raw_path = folder / 'vote_counts_new.tif'
    csv_path = folder / 'band_classes_new.csv'
    raw_receipt = receipt(raw_path); csv_receipt = receipt(csv_path)
    mask_path = output / 'inputs' / f'label_ice_{age}.tif'
    info = build_label_ice(raw_path, csv_path, reference, mask_path)
    check(raw_receipt); check(csv_receipt)
    with rio.open(mask_path, 'r+') as mask:
        mask.update_tags(age_bp=str(age),labels_sha256=raw_receipt['sha256'],mapping_sha256=csv_receipt['sha256'])
    print(f'Prepared label-ice audit {age}: {info["counts"]}', flush=True)
    return str(age), {'labels': raw_receipt, 'mapping': csv_receipt,
                      'mask': receipt(mask_path), 'audit': info}


def plan(args):
    import rasterio as rio
    root = args.input_root.resolve(strict=True)
    output = args.output_root.resolve()
    if output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Choose a separate output directory, outside the original predictions')
    water_path = args.water_mask.resolve(strict=True)
    archive = args.land_zip.resolve(strict=True)
    labels_root = args.label_root.resolve(strict=True)
    if output == labels_root or output.is_relative_to(labels_root) or labels_root.is_relative_to(output):
        raise ValueError('Output must be isolated from corrected source labels')
    for source in [water_path, archive]:
        if source.is_relative_to(output):
            raise ValueError('Inputs cannot be inside the new output directory')
    manifest_path = args.manifest.resolve(strict=True) if getattr(args, 'manifest', None) else root / 'prediction_manifest.json'
    manifest = read(manifest_path)
    setups = getattr(args, 'setups', ['B', 'D'])
    entries = []
    seen = set()
    for item in manifest['files']:
        if item['setup'] not in setups:
            continue
        if (item['method'], item['overlap']) != ('gaussian', 128):
            raise ValueError('Input export must contain Gaussian overlap-128 predictions only')
        rel = safe_relative(item['file'])
        expected = f'{item["setup"]}/landcover_LCov{item["age_bp"]:05d}_gaussian_overlap128_predicted.tif'
        if str(rel) != expected or item['age_bp'] not in AGES or item['setup'] != rel.parts[0]:
            raise ValueError('Prediction setup/age/name identity mismatch')
        if item['file'] in seen:
            raise ValueError('Duplicate manifest filename')
        seen.add(item['file'])
        source = (root / str(rel)).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError('Prediction path escaped input root')
        rec = {'path': str(source), 'bytes': item['bytes'], 'sha256': item['sha256']}
        check(rec)
        target = rel.with_name(rel.stem + '_icewater.tif')
        entries.append({'source': rec, 'output': str(target),
                        'setup': rel.parts[0], 'age_bp': item['age_bp']})
    if not entries:
        raise ValueError('No completed input predictions')
    for setup in setups:
        selected = [item['age_bp'] for item in entries if item['setup'] == setup]
        expected_ages = sorted(selected) if getattr(args, 'available_completed', False) else AGES
        if not selected or len(selected) != len(set(selected)) or sorted(selected) != expected_ages or manifest.get('completed_ages', {}).get(setup) != expected_ages:
            raise ValueError(f'{setup}: all 39 completed ages must be present in the final downloaded export before planning combined postprocessing')
    selected_ages = sorted({item['age_bp'] for item in entries})
    zip_receipt = receipt(archive)
    water_receipt = receipt(water_path)
    manifest_receipt = receipt(manifest_path)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'inputs').mkdir()
    domain_path = output / 'inputs/natural_earth_land_envelope.tif'
    label_sources = {}
    with rio.open(entries[0]['source']['path']) as reference:
        with rio.open(water_path) as water:
            aligned(reference, water)
        source_metadata = make_land_domain(archive, reference, domain_path)
        grid = {'width': reference.width, 'height': reference.height,
                'crs': str(reference.crs), 'transform': list(reference.transform)}
        # Workers own their label/mask handles. Only immutable grid metadata is shared.
        grid_reference = SimpleNamespace(width=reference.width,height=reference.height,
            crs=reference.crs,transform=reference.transform,profile=reference.profile.copy())
        workers = getattr(args, 'label_workers', 1)
        if not 1 <= workers <= 4:raise ValueError('Use one to four independent label readers')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(prepare_label_age, age, labels_root, output, grid_reference) for age in selected_ages]
            for future in as_completed(futures):
                age, result = future.result();label_sources[age] = result
        label_sources = dict(sorted(label_sources.items(), key=lambda item:int(item[0])))
    with rio.open(water_path) as water, rio.open(domain_path) as domain:
        for item in entries:
            item['label_ice_age'] = str(item['age_bp'])
            with rio.open(label_sources[item['label_ice_age']]['mask']['path']) as label_ice:
                item['audit'] = inspect_map(item['source']['path'], water, domain, label_ice)
            print(f'Audited {item["setup"]} {item["age_bp"]}: {item["audit"]}', flush=True)
    # Reject source mutation during audit; originals are always read-only.
    for rec in [zip_receipt, water_receipt, manifest_receipt] + [e['source'] for e in entries]:
        check(rec)
    record = {'version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'output_root': str(output), 'input_root': str(root), 'policy': POLICY,
              'selected_setups': setups, 'selected_ages': selected_ages,
              'available_completed_subset': bool(getattr(args, 'available_completed', False)),
              'source_url': SOURCE_URL, 'land_zip': zip_receipt, 'source_metadata': source_metadata,
              'water_mask': water_receipt, 'input_manifest': manifest_receipt,
              'land_domain': receipt(domain_path), 'grid': grid,
              'label_sources': label_sources, 'label_policy_sha256': sha(SCRIPT.with_name('label_ice_policy.py')),
              'script_sha256': sha(SCRIPT), 'predictions': entries, 'corrected_maps_written': 0}
    save(output / 'water_plan.json', record)
    save(output / 'water_plan.sha256.json', {'sha256': sha(output / 'water_plan.json')})
    print(f'PLAN ONLY: review {output / "water_plan.json"}. No corrected predictions written.')


def apply(args):
    import numpy as np
    import rasterio as rio
    path = args.plan.resolve(strict=True)
    record = read(path)
    if sha(path) != read(path.with_name('water_plan.sha256.json'))['sha256']:
        raise ValueError('Plan changed')
    if record['policy'] != POLICY or record['script_sha256'] != sha(SCRIPT):
        raise ValueError('Policy or script differs from reviewed plan')
    if record['label_policy_sha256'] != sha(SCRIPT.with_name('label_ice_policy.py')):
        raise ValueError('Label-ice policy code changed after planning')
    output = Path(record['output_root']).resolve(strict=True)
    if path.parent != output:
        raise ValueError('Plan moved outside its prepared directory')
    for key in ['land_zip', 'water_mask', 'input_manifest', 'land_domain']:
        check(record[key])
    for age in record['label_sources'].values():
        for key in ['labels', 'mapping', 'mask']:
            check(age[key])
    for item in record['predictions']:
        check(item['source'])
        target = output_path(output, item['output'])
        if target.exists() or target.with_suffix('.tif.partial').exists():
            raise FileExistsError(f'Corrected output already exists: {target}')
    # Retain this duplicate/failure guard on failure. Never silently resume.
    with (output / 'apply-started.json').open('x', encoding='utf-8') as stream:
        json.dump({'plan_sha256': sha(path), 'started_utc': datetime.now(timezone.utc).isoformat()}, stream)
    records = []
    with rio.open(record['water_mask']['path']) as water, rio.open(record['land_domain']['path']) as domain:
        for item in record['predictions']:
            target = output_path(output, item['output'])
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix('.tif.partial')
            label_record = record['label_sources'][item['label_ice_age']]
            with rio.open(item['source']['path']) as src, rio.open(label_record['mask']['path']) as label_ice:
                aligned(src, water); aligned(src, domain); aligned(src, label_ice)
                tags = src.tags()
                with rio.open(temporary, 'w', **src.profile) as dst:
                    counts = {}
                    for _, win in src.block_windows(1):
                        corrected, row = correct_block(src.read(1, window=win), water.read(1, window=win), domain.read(1, window=win), label_ice.read(1, window=win))
                        dst.write(corrected, 1, window=win)
                        for key, value in row.items():
                            counts[key] = counts.get(key, 0) + value
                    dst.update_tags(**tags)
                    dst.update_tags(postprocess_policy=POLICY['id'], natural_earth_zip_sha256=record['land_zip']['sha256'],
                                    source_prediction_sha256=item['source']['sha256'],
                                    water_mask_sha256=record['water_mask']['sha256'],
                                    land_domain_sha256=record['land_domain']['sha256'],
                                    imposed_freshwater_code='210', ocean_code='255', ice_code='220',
                                    label_ice_sha256=label_record['mask']['sha256'],
                                    corrected_labels_sha256=label_record['labels']['sha256'],
                                    label_assisted_ice='true',
                                    product_role='label-assisted postprocessed copy; not chain feedback or independent evaluation; no corresponding adjusted confidence')
                    try:
                        palette = src.colormap(1)
                    except ValueError:
                        palette = None
                    if palette:
                        dst.write_colormap(1, palette)
            if counts != item['audit']:
                raise ValueError('Apply counts differ from reviewed audit')
            # Reopen and verify every output pixel against the intended operation.
            with rio.open(temporary) as dst, rio.open(item['source']['path']) as src, rio.open(label_record['mask']['path']) as label_ice:
                aligned(src, dst); aligned(src, label_ice)
                for _, win in src.block_windows(1):
                    expected, _ = correct_block(src.read(1, window=win), water.read(1, window=win), domain.read(1, window=win), label_ice.read(1, window=win))
                    if not np.array_equal(expected, dst.read(1, window=win)):
                        raise ValueError('Corrected raster verification failed')
            check(item['source'])
            temporary.replace(target)
            records.append({'file': str(target.relative_to(output).as_posix()), 'setup': item['setup'],
                            'age_bp': item['age_bp'], 'source': item['source'],
                            'product': receipt(target), 'audit': counts})
            print(f'Wrote verified copy: {target}', flush=True)
    save(output / 'water_completed.json', {'policy': POLICY, 'plan_sha256': sha(path),
                                         'files': records, 'originals_modified': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir', type=Path, help='Optional existing directory containing NumPy/Rasterio packages')
    parser.add_argument('--vector-package-dir', type=Path, help='Optional isolated Fiona installation')
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--input-root', type=Path, default=DEFAULT_INPUT)
    p.add_argument('--manifest', type=Path, help='Explicit verified download manifest, including D recovery exports')
    p.add_argument('--setups', nargs='+', choices=['B','D'], default=['B','D'])
    p.add_argument('--available-completed', action='store_true', help='Process only the explicitly selected completed-map snapshot')
    p.add_argument('--label-workers', type=int, default=1, help='Independent source readers, 1..4')
    p.add_argument('--water-mask', type=Path, default=DEFAULT_WATER)
    p.add_argument('--land-zip', type=Path, default=DEFAULT_ZIP)
    p.add_argument('--label-root', type=Path, default=DEFAULT_LABELS,
                   help='Corrected age-specific raw observer labels; read in place, never staged locally')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    p = sub.add_parser('apply'); p.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    os.environ['GDAL_PAM_ENABLED'] = 'NO'
    if args.vector_package_dir:
        sys.path.insert(0, str(args.vector_package_dir.resolve(strict=True)))
    if args.package_dir:
        sys.path.insert(0, str(args.package_dir.resolve(strict=True)))
        proj = args.package_dir / 'rasterio/proj_data'
        if proj.is_dir():
            os.environ['PROJ_DATA'] = str(proj.resolve())
    globals()[args.action](args)


if __name__ == '__main__':
    main()
