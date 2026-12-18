"""Download, install and verify the versioned manuscript input packages."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'data-packages/catalog.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_file(path, receipt):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != receipt['bytes'] or sha(path) != receipt['sha256']:
        raise ValueError(f'Missing or changed file: {path}')


def safe_path(root, relative):
    # ZIP and catalog paths use POSIX separators, even on Windows.
    if not isinstance(relative, str) or '\\' in relative or ':' in relative:
        raise ValueError(f'Unsafe package path: {relative}')
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or relative != parts.as_posix() or any(p in ('.', '..') for p in parts.parts):
        raise ValueError(f'Unsafe package path: {relative}')
    root = Path(root).resolve()
    target = (root / relative).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f'Package path escapes destination: {relative}')
    return target


def metadata(catalog, package):
    catalog = Path(catalog).resolve(strict=True)
    data = read(catalog)
    if data['schema_version'] != 1:
        raise ValueError('Unsupported catalog version')
    entry = data['packages'][package]
    manifest_path = safe_path(catalog.parent, entry['manifest'])
    check_file(manifest_path, entry['manifest_receipt'])
    manifest = read(manifest_path)
    if manifest['schema_version'] != 1 or manifest['package_id'] != package:
        raise ValueError('Package manifest identity differs')
    if manifest['complete'] != (len(manifest['missing']) == 0):
        raise ValueError('Package completeness disagrees with its missing-input list')
    paths = [item['path'] for item in manifest['files']]
    if len(set(paths)) != len(paths) or 'manifest.json' in paths:
        raise ValueError('Duplicate or reserved payload path')
    for path in paths:
        safe_path(catalog.parent, path)
    return entry, manifest, manifest_path


def verify(package, directory, catalog=CATALOG, require_complete=False):
    entry, manifest, _ = metadata(catalog, package)
    directory = Path(directory).resolve(strict=True)
    check_file(directory / 'manifest.json', entry['manifest_receipt'])
    for item in manifest['files']:
        check_file(safe_path(directory, item['path']), item)
    report = dict(package=package, verified_files=len(manifest['files']),
                  complete=manifest['complete'], missing_required=len(manifest['missing']),
                  directory=str(directory))
    if require_complete and not manifest['complete']:
        raise ValueError(f'{package} is incomplete: {len(manifest["missing"])} required inputs are listed in its manifest')
    return report


def install(package, archive, directory, catalog=CATALOG):
    entry, manifest, _ = metadata(catalog, package)
    archive = Path(archive).resolve(strict=True)
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(f'Installation destination already exists: {directory}')
    if archive.is_relative_to(directory):
        raise ValueError('Installation cannot contain its source archive')
    print(f'Checking archive checksum: {archive.name}', flush=True)
    check_file(archive, entry['archive'])
    expected = {item['path']: item for item in manifest['files']}
    expected['manifest.json'] = entry['manifest_receipt']
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if len(members) != len(expected) or {m.filename for m in members} != set(expected):
            raise ValueError('Archive members differ from trusted manifest')
        for member in members:
            safe_path(directory, member.filename)
            mode = (member.external_attr >> 16) & 0xFFFF
            if member.is_dir() or stat.S_ISLNK(mode) or member.flag_bits & 1:
                raise ValueError('Directory, symlink or encrypted ZIP member rejected')
            if member.file_size != expected[member.filename]['bytes']:
                raise ValueError('Unpacked member size differs from trusted manifest')
        directory.mkdir(parents=True, exist_ok=False)
        for member in members:
            target = safe_path(directory, member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            copied = 0
            with source.open(member) as inp, target.open('xb') as out:
                for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                    copied += len(block)
                    if copied > expected[member.filename]['bytes']:
                        raise ValueError('Extracted data exceeds trusted size')
                    out.write(block)
                    digest.update(block)
            if copied != expected[member.filename]['bytes'] or digest.hexdigest() != expected[member.filename]['sha256']:
                raise ValueError(f'Extracted member checksum differs: {member.filename}')
    # Every extracted byte was checked above; avoid a second multi-GB read here.
    return dict(package=package, directory=str(directory), verified_files=len(manifest['files']),
                complete=manifest['complete'], missing_required=len(manifest['missing']))


def download(package, directory, cache, catalog=CATALOG, url=None):
    if Path(directory).exists():
        raise FileExistsError(f'Installation destination already exists: {directory}')
    entry, _, _ = metadata(catalog, package)
    url = url or entry.get('download_url')
    if not url:
        raise ValueError('No published download URL is configured yet. Use install --archive for the local ZIP, or supply --url after hosting it.')
    if not url.startswith(('https://', 'http://')):
        raise ValueError('Download URL must use HTTPS or HTTP')
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    archive = safe_path(cache, entry['archive']['filename'])
    partial = archive.with_name(archive.name + '.partial')
    if archive.exists():
        print('Checking cached archive...', flush=True)
        check_file(archive, entry['archive'])
    else:
        if partial.exists():
            raise FileExistsError(f'Partial download already exists: {partial}')
        count = 0
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as response, partial.open('xb') as out:
            for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                count += len(block)
                if count > entry['archive']['bytes']:
                    raise ValueError('Download exceeds trusted archive size')
                out.write(block)
                digest.update(block)
        if count != entry['archive']['bytes'] or digest.hexdigest() != entry['archive']['sha256']:
            raise ValueError('Download checksum differs; partial archive retained for inspection')
        partial.rename(archive)
    return install(package, archive, directory, catalog)


def installed_directory(package, data_root, catalog=CATALOG):
    entry, manifest, _ = metadata(catalog, package)
    versioned = Path(data_root) / f'{package}-{manifest["package_version"]}'
    marker = versioned / 'manifest.json'
    if marker.is_file() and marker.stat().st_size == entry['manifest_receipt']['bytes'] and sha(marker) == entry['manifest_receipt']['sha256']:
        return versioned
    return Path(data_root) / package


def check_workflow(workflow, data_root, catalog=CATALOG):
    packages = ['shared-inputs'] if workflow == 'snapshot' else ['shared-inputs', 'sequential-inputs']
    reports = [verify(name, installed_directory(name, data_root, catalog), catalog) for name in packages]
    missing = []
    for name in packages:
        _, manifest, _ = metadata(catalog, name)
        missing.extend(item for item in manifest['missing'] if workflow in item['required_by'])
    return dict(workflow=workflow, ready=not missing, packages=reports, missing=missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('list')
    for name in ('download', 'install', 'verify'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--package', required=True, choices=['shared-inputs', 'sequential-inputs'])
        cmd.add_argument('--directory', type=Path)
        if name == 'download':
            cmd.add_argument('--url')
            cmd.add_argument('--cache', type=Path, default=ROOT / 'data/downloads')
        elif name == 'install':
            cmd.add_argument('--archive', type=Path, help='Defaults to the current catalog archive under dist/data-packages/')
        else:
            cmd.add_argument('--require-complete', action='store_true')
    cmd = sub.add_parser('check')
    cmd.add_argument('--workflow', choices=['snapshot', 'production', 'validation', 'postprocessing'], required=True)
    cmd.add_argument('--data-root', type=Path, default=ROOT / 'data/packages')
    args = parser.parse_args()
    try:
        if args.action == 'list':
            result = []
            for name in read(args.catalog)['packages']:
                entry, manifest, _ = metadata(args.catalog, name)
                result.append(dict(package=name, archive=entry['archive']['filename'], bytes=entry['archive']['bytes'],
                                   complete=manifest['complete'], files=len(manifest['files']),
                                   missing=len(manifest['missing']), download_url=entry.get('download_url')))
        elif args.action == 'check':
            result = check_workflow(args.workflow, args.data_root, args.catalog)
        else:
            directory = args.directory or (installed_directory(args.package, ROOT / 'data/packages', args.catalog)
                                           if args.action == 'verify' else ROOT / 'data/packages' / args.package)
            if args.action == 'install':
                entry, _, _ = metadata(args.catalog, args.package)
                archive = args.archive or ROOT / 'dist/data-packages' / entry['archive']['filename']
                result = install(args.package, archive, directory, args.catalog)
            elif args.action == 'download':
                result = download(args.package, directory, args.cache, args.catalog, args.url)
            else:
                result = verify(args.package, directory, args.catalog, args.require_complete)
        print(json.dumps(result, indent=2))
        if args.action == 'check' and not result['ready']:
            raise SystemExit(2)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as error:
        parser.exit(2, f'{error}\n')


if __name__ == '__main__':
    main()
