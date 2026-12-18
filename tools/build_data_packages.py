"""Build local input archives; absent scientific inputs stay explicitly missing."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from data_packages import ROOT, metadata, read, safe_path, sha

AGES = list(range(1000, 20001, 500))
SHARED = ['paleo/modern/all_ENVI_ALA_masked.tif', 'paleo/modern/ALA_reclass.tif',
          'paleo/modern/water_mask.tif', 'history/climate_stats.npz', 'helpers/LC_complete.csv']


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def geometry_id(fold):
    windows = sorted((tuple(tile['window']), tile['split']) for tile in fold['tiles'])
    return identity(windows)


def write_current_release(catalog, directory):
    lines = ['# Current data package release', '', f'Catalog release: `{catalog["release"]}`.', '',
             '| Package | Local archive filename | Bytes | Included files | Missing inputs | Status |',
             '|---|---|---:|---:|---:|---|']
    for package, entry in catalog['packages'].items():
        path = directory / entry['manifest']
        if sha(path) != entry['manifest_receipt']['sha256']:
            raise ValueError('Manifest differs while writing release summary')
        manifest = read(path)
        status = 'complete' if manifest['complete'] else '**incomplete**'
        lines.append(f'| {package} | `{entry["archive"]["filename"]}` | {entry["archive"]["bytes"]:,} | {len(manifest["files"])} | {len(manifest["missing"])} | {status} |')
    lines += ['', 'Archive files are under `dist/data-packages/` outside Git. Installation selects the archive named in the current catalog.',
              'See [the exact missing-input list](MISSING_FILES.md) and [installation instructions](README.md).',
              'Data completeness does not claim that a new model run or public upload has been performed.', '']
    (directory / 'CURRENT_RELEASE.md').write_text('\n'.join(lines), encoding='utf-8')


def archive(package_id, version, files, missing, output, manifest_dir, descriptions):
    filename = f'{package_id}-{version}.zip'
    target = output / filename
    partial = target.with_name(target.name + '.partial')
    if target.exists() or partial.exists():
        raise FileExistsError(f'Build destination already exists: {target}')
    manifest = dict(schema_version=1, package_id=package_id, package_version=version,
                    complete=not missing, files=[{k: v for k, v in item.items() if k != 'source'} for item in files],
                    missing=missing, descriptions=descriptions,
                    layout='Paths relative to the extracted package root; no server paths required',
                    note='A complete shared package supports the repository snapshot. An incomplete sequential package cannot run the full manuscript workflows.')
    manifest_data = encoded(manifest)
    required_space = sum(item['bytes'] for item in files) + 10 * 1024 * 1024
    if shutil.disk_usage(output).free < required_space:
        raise OSError('Not enough disk space for the archive')
    with zipfile.ZipFile(partial, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as destination:
        for item in files:
            print(f'{package_id}: adding {item["path"]} ({item["bytes"]:,} bytes)', flush=True)
            info = zipfile.ZipInfo(item['path'], date_time=(2026, 12, 18, 0, 0, 0))
            info.external_attr = (0o100644 << 16)
            digest = hashlib.sha256()
            count = 0
            progress = 512 * 1024 * 1024
            with Path(item['source']).open('rb') as source, destination.open(info, 'w', force_zip64=True) as out:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                    out.write(block)
                    digest.update(block)
                    count += len(block)
                    if count >= progress:
                        print(f'  {count / 1e9:.2f} GB streamed', flush=True)
                        progress += 512 * 1024 * 1024
            if count != item['bytes'] or digest.hexdigest() != item['sha256']:
                raise ValueError(f'Source differs from frozen receipt: {item["path"]}')
        info = zipfile.ZipInfo('manifest.json', date_time=(2026, 12, 18, 0, 0, 0))
        info.external_attr = (0o100644 << 16)
        destination.writestr(info, manifest_data)
    print(f'{package_id}: hashing completed archive', flush=True)
    archive_receipt = dict(filename=filename, bytes=partial.stat().st_size, sha256=sha(partial))
    partial.rename(target)
    manifest_name = f'{package_id}.manifest.json'
    (manifest_dir / manifest_name).write_bytes(manifest_data)
    return dict(manifest=manifest_name,
                manifest_receipt=dict(bytes=len(manifest_data), sha256=hashlib.sha256(manifest_data).hexdigest()),
                archive=archive_receipt, download_url=None), manifest


def collect(args):
    pinned = read(ROOT / 'workflows/sequential_reconstruction/engine/reference/historical-input-manifest.json')['files']
    repo_sources = read(ROOT / 'provenance/sources.json')['files']
    shared, shared_missing = [], []
    sequential, missing = [], []
    observer_receipts = {}
    if args.sequential_source:
        transfer_path = args.sequential_source / 'observer_labels-transfer.json'
        if transfer_path.is_file():
            transfer = read(transfer_path)
            if not transfer['complete'] or transfer['ages_bp'] != AGES or transfer['file_count'] != 78:
                raise ValueError('Observer-label transfer receipt is incomplete')
            observer_receipts = {item['path']: item for item in transfer['files']}

    def add(files, absent, relative, source, expected=None, required_by=None, reason='Not available in the selected local sources'):
        required_by = required_by or ['snapshot', 'production', 'validation']
        if source is None or not source.is_file():
            absent.append(dict(path=relative, required_by=required_by, reason=reason))
            return
        receipt = expected or dict(bytes=source.stat().st_size, sha256=sha(source))
        if source.stat().st_size != receipt['bytes']:
            raise ValueError(f'Source size differs: {source}')
        files.append(dict(path=relative, source=str(source), bytes=receipt['bytes'], sha256=receipt['sha256'],
                          required_by=required_by))

    for relative in SHARED:
        add(shared, shared_missing, relative, args.shared_inputs / relative, pinned[relative])
    for age in AGES:
        for name in ('vote_counts_new.tif', 'band_classes_new.csv'):
            relative = f'observer_labels/LCov_{age}/{name}'
            candidate = args.sequential_source / relative if args.sequential_source else None
            expected = None
            if candidate is not None and candidate.is_file() and observer_receipts:
                expected = observer_receipts[f'LCov_{age}/{name}']
            if candidate is None or not candidate.is_file():
                repo_relative = f'examples/snapshot_5ka/data/observer_labels/LCov_{age}/{name}'
                candidate = ROOT / repo_relative
                expected = repo_sources.get(repo_relative)
            add(sequential, missing, relative, candidate, expected,
                required_by=['production', 'validation', 'postprocessing'],
                reason='Verified corrected December-10 observer labels are not available locally; older experiment labels are not substitutes')
    reference = ROOT / 'workflows/sequential_spatial_validation/engine/reference'
    expected_geometry = read(reference / 'fold_reference.json')['fold_01_geometry_sha256']
    for index in range(3):
        relative = f'folds/fold_{index:02d}.json'
        candidate = args.sequential_source / relative if args.sequential_source else None
        expected = None
        if index == 1 and (candidate is None or not candidate.is_file()):
            candidate = reference / 'spatial_fold_01.json'
            expected = repo_sources[candidate.relative_to(ROOT).as_posix()]
        if index == 1 and candidate and candidate.is_file() and geometry_id(read(candidate)) != expected_geometry:
            raise ValueError('Middle fold does not match the archived original geometry')
        add(sequential, missing, relative, candidate, expected, required_by=['validation'],
            reason='Original fold assignment file is absent; do not generate a replacement split')
    manifest_path = args.sequential_source / 'dynamic_ice/manifest.json' if args.sequential_source else None
    add(sequential, missing, 'dynamic_ice/manifest.json', manifest_path, required_by=['production', 'validation'],
        reason='Original verified dynamic-ice cache manifest is not available locally')
    ice = None
    if manifest_path and manifest_path.is_file():
        ice = read(manifest_path)
        payload = {key: value for key, value in ice.items() if key != 'mask_id'}
        if ice['mask_id'] != identity(payload) or ice['water_mask_sha256'] != pinned['paleo/modern/water_mask.tif']['sha256']:
            raise ValueError('Dynamic-ice cache identity or water-mask identity differs')
        tree = ast.parse((ROOT / 'workflows/sequential_reconstruction/engine/ice.py').read_text(encoding='utf-8-sig'))
        policy = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'POLICY' for t in node.targets))
        if ice['policy'] != policy:
            raise ValueError('Dynamic-ice policy differs')
        source_name = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'SOURCE_NAME' for t in node.targets))
        if ice['source_name'] != source_name:
            raise ValueError('Dynamic-ice source is not the original registered ICEM dataset')
    for age in AGES:
        entry = ice['masks'].get(str(age)) if ice else None
        if entry:
            if entry['source_index'] != (26100-age)//100:
                raise ValueError('Dynamic-ice chronology differs')
            candidate = safe_path(manifest_path.parent, entry['file'])
            relative = 'dynamic_ice/' + entry['file']
            expected = dict(bytes=candidate.stat().st_size, sha256=entry['sha256']) if candidate.is_file() else None
            add(sequential, missing, relative, candidate, expected, required_by=['production', 'validation'])
        else:
            missing.append(dict(path=None, input_id=f'dynamic_ice_{age}', age_bp=age,
                                required_by=['production', 'validation'],
                                reason=f'Original age-{age} dynamic mask missing; exact filename must come from masks["{age}"]["file"] in the missing ice manifest'))
    for name, source in [('ne_50m_land.zip', args.natural_earth_zip), ('ne_50m_land.source.json', args.natural_earth_source)]:
        expected = None
        if name.endswith('.zip') and source:
            metadata = read(ROOT / 'provenance/natural_earth_source.json')
            expected = {key: metadata[key] for key in ('bytes', 'sha256')}
        add(sequential, missing, 'postprocessing/' + name, source, expected, required_by=['postprocessing'])
    return shared, shared_missing, sequential, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-inputs', type=Path, required=True)
    parser.add_argument('--sequential-source', type=Path,
                        help='Optional local directory with observer_labels/, dynamic_ice/ and folds/')
    parser.add_argument('--natural-earth-zip', type=Path)
    parser.add_argument('--natural-earth-source', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/data-packages')
    parser.add_argument('--version', default='2026-12-18-v1')
    parser.add_argument('--sequential-only', action='store_true',
                        help='Reuse the catalogued shared package unchanged and rebuild only sequential inputs')
    args = parser.parse_args()
    if any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._' for c in args.version):
        parser.error('Version may contain only letters, numbers, dash, dot and underscore')
    args.shared_inputs = args.shared_inputs.resolve(strict=True)
    if args.sequential_source:
        args.sequential_source = args.sequential_source.resolve(strict=True)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_dir = ROOT / 'data-packages'
    manifest_dir.mkdir(exist_ok=True)
    shared, shared_missing, sequential, missing = collect(args)
    if shared_missing:
        raise ValueError(f'The shared package cannot be completed: {shared_missing}')
    catalog = dict(schema_version=1, release=args.version, packages={})
    notes = dict(environment='Original aligned twelve-band predictor raster; no resampling or value changes',
                 modern='Original modern categorical map; never replaced with an adjusted export',
                 normalization='Historical global mean/std used for production/snapshot; validation recomputes TRAIN-only values',
                 distance='Original class-distance CSV, retained even though D distance loss and ecological smoothing are off')
    if args.sequential_only:
        existing, _, _ = metadata(manifest_dir / 'catalog.json', 'shared-inputs')
        catalog['packages']['shared-inputs'] = existing
        print(f'Reusing shared package unchanged: {existing["archive"]["filename"]}', flush=True)
    else:
        catalog['packages']['shared-inputs'], _ = archive('shared-inputs', args.version, shared, [], args.output, manifest_dir, notes)
    catalog['packages']['sequential-inputs'], sequential_manifest = archive('sequential-inputs', args.version, sequential, missing,
        args.output, manifest_dir, dict(labels='Corrected raw observer votes and matching band-order CSVs',
            folds='Original fold geography; renamed middle-fold reference keeps identical file bytes',
            ice='Only original verified dynamic cache files qualify; recovered presentation masks are not substituted',
            postprocessing='Exact Natural Earth source ZIP and recorded provenance'))
    transfer_path = args.sequential_source / 'observer_labels-transfer.json' if args.sequential_source else None
    if transfer_path and transfer_path.is_file():
        transfer = read(transfer_path)
        transfer.pop('source_root', None)
        transfer['source_description'] = 'User-provided corrected landcoverchange_redo/observer_labels shared folder'
        (manifest_dir / 'observer-labels-transfer.json').write_bytes(encoded(transfer))
    (manifest_dir / 'catalog.json').write_bytes(encoded(catalog))
    report = dict(release=args.version, shared_package_complete=True, sequential_package_complete=not missing,
                  included_sequential_files=[item['path'] for item in sequential_manifest['files']], missing=missing,
                  excluded_local_candidates=[dict(path='pure-legacy-10000-bundle/inputs/paleo/LCov_10000/',
                      reason='Older experiment input; not verified as the corrected December-10 label source'),
                      dict(path='hidden validation fixture directories', reason='Synthetic test inputs are not scientific data')],
                  additional_limitations=['Original software environment lock is not yet verified for the D manuscript runs',
                      'Dataset redistribution terms and final archive download URLs require completion before publication'])
    (manifest_dir / 'missing-files.json').write_bytes(encoded(report))
    lines = ['# Missing files in the locally assembled sequential package', '',
             f'Release `{args.version}`. Shared package: complete. Sequential package: **{"incomplete" if missing else "complete"}**.', '',
             f'Included sequential files: {len(sequential)}. Missing required inputs: **{len(missing)}**.', '',
             'The list reflects the selected local inputs and checksum-verified transfers. Archive assembly reads local files only.', '',
             '| Missing file or input | Required for | Reason |', '|---|---|---|']
    for item in missing:
        name = f'`{item["path"]}`' if item['path'] else f'Age {item["age_bp"]} BP dynamic-ice raster (filename unresolved)'
        lines.append(f'| {name} | {", ".join(item["required_by"])} | {item["reason"]} |')
    ice_note = ('- Exact cached ice filenames cannot be listed until the original manifest is obtained. All 39 required ages are listed individually above.'
                if any(item.get('path') is None for item in missing) else
                '- Cached ice filenames are resolved from the original manifest; the package manifest lists every included file.')
    lines += ['', '## Important distinctions', '', ice_note,
              '- The middle-fold geometry is checked against the archived reference; the selected original source JSON bytes are preserved.',
              '- Older 10 ka labels and synthetic fixtures were excluded rather than presented as corrected manuscript inputs.',
              '- Fresh complete chains generate their own weights and confidence. Missing trained checkpoints are not blockers for training from 1 ka.',
              '- Replay of an already completed 5 ka production runtime still needs the separate checkpoints/receipts described in `docs/remaining_transfers.md`.',
              '- The exact original software lock remains a release task, not a hidden payload file. Published data links and licensing are recorded in the download guide.', '']
    (manifest_dir / 'MISSING_FILES.md').write_text('\n'.join(lines), encoding='utf-8')
    write_current_release(catalog, manifest_dir)
    print(json.dumps(dict(output=str(args.output), packages=catalog['packages'], missing_inputs=len(missing)), indent=2), flush=True)


if __name__ == '__main__':
    main()
