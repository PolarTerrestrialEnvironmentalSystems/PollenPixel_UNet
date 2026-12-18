"""Recover original Albedo ice/fold inputs, verify them, and rebuild locally."""
import argparse
import ast
import base64
import codecs
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import uuid

import albedo_input_contract as contract
import build_data_packages as builder
from data_packages import ROOT, check_file, install, metadata, read, sha

PROJECT = '/albedo/work/projects/p_landcoverUNET/unet'
ICE_PLAN = PROJECT + '/runs/historical_selected_icefix_20261209_103534/suite/control/plan.json'
PRODUCTION_CHAIN = PROJECT + '/runs/something_old_new_sequential_BD_20261210_190023/control/chain.json'
GEOMETRY = ROOT / 'workflows/sequential_spatial_validation/engine/fold_geometry.py'


class RecoveryDownloadError(RuntimeError):
    """The SSH/export failure has a persistent stderr log and untouched staging."""


def stream_ssh(command, *, input, stdout, stderr_log, check=True):
    """Keep SSH prompts/progress visible while saving the complete error output."""
    with Path(stderr_log).open('xb') as log, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.PIPE) as process:
        failures = []

        def copy_stderr():
            decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            try:
                while True:
                    block = os.read(process.stderr.fileno(), 8192)
                    if not block:
                        break
                    log.write(block)
                    log.flush()
                    try:
                        sys.stderr.write(decoder.decode(block))
                        sys.stderr.flush()
                    except (OSError, ValueError):
                        pass  # still retain the log if the output console was closed
            except BaseException as error:
                failures.append(error)

        thread = threading.Thread(target=copy_stderr, daemon=True)
        thread.start()
        try:
            try:
                process.stdin.write(input)
            except BrokenPipeError:
                pass  # the SSH/remote error is read from stderr below
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.wait()
        except BaseException:
            process.kill()
            process.wait()
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            raise
        finally:
            thread.join()
            process.stderr.close()
        if failures:
            raise OSError('Could not retain SSH stderr') from failures[0]
        if check and process.returncode:
            log.flush()
            raise subprocess.CalledProcessError(process.returncode, command, stderr=Path(stderr_log).read_bytes()[-16384:])
    return subprocess.CompletedProcess(command, process.returncode)


def load_geometry():
    spec = importlib.util.spec_from_file_location('_albedo_geometry', GEOMETRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_contract():
    tree = ast.parse((ROOT / 'workflows/sequential_reconstruction/engine/ice.py').read_text(encoding='utf-8-sig'))
    constants = {target.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 for target in node.targets if isinstance(target, ast.Name) and target.id in ('POLICY', 'SOURCE_NAME')}
    pinned = read(ROOT / 'workflows/sequential_reconstruction/engine/reference/historical-input-manifest.json')['files']
    grid = read(ROOT / 'data-packages/raster_metadata.json')['paleo/modern/all_ENVI_ALA_masked.tif']
    return dict(ice_policy=constants['POLICY'], ice_source_name=constants['SOURCE_NAME'],
                production_chain_sha256=read(ROOT / 'provenance/albedo_source_reference.json')['production_chain_sha256'],
                water_sha256=pinned['paleo/modern/water_mask.tif']['sha256'],
                grid={key: grid[key] for key in ('width', 'height', 'crs', 'transform')},
                fold_reference=read(ROOT / 'workflows/sequential_spatial_validation/engine/reference/fold_reference.json'))


def configuration(args):
    return dict(project=args.project, ice_manifest=args.ice_manifest, ice_source_plan=args.ice_source_plan or ICE_PLAN,
                production_chain=args.production_chain if args.ice_source_plan is None else None,
                fold_dir=args.fold_dir, expected=expected_contract(), max_bytes=args.max_transfer_mib*1024*1024)


def remote_script():
    script = 'import sys, types, json, base64\nCONFIG=json.loads(base64.b64decode(sys.argv[1]))\n'
    for name, path in [('albedo_input_contract', ROOT / 'tools/albedo_input_contract.py'),
                       ('_albedo_geometry', GEOMETRY)]:
        source = path.read_text(encoding='utf-8-sig')
        script += f'm=types.ModuleType({name!r})\nexec(compile({source!r},{name!r},"exec"),m.__dict__)\nsys.modules[{name!r}]=m\n'
    source = (ROOT / 'tools/albedo_export_inputs.py').read_text(encoding='utf-8-sig')
    script += f'exec(compile({source!r},"albedo_export_inputs.py","exec"),globals())\n'
    return script.encode('utf-8')


def download(args, runner=None):
    if not re.fullmatch('[A-Za-z0-9_.@-]+', args.host) or args.host.startswith('-'):
        raise ValueError('Invalid SSH host')
    if args.remote_python.startswith('-') or '\n' in args.remote_python:
        raise ValueError('Invalid remote Python executable')
    config = configuration(args)
    parent = ROOT / 'data/albedo-recovery'
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    transfer = parent / stamp
    transfer.mkdir(exist_ok=False)
    (transfer / 'request.json').write_bytes(builder.encoded(config))
    encoded = base64.b64encode(json.dumps(config).encode()).decode('ascii')
    command = f'exec {shlex.quote(args.remote_python)} -S -B - {shlex.quote(encoded)}'
    ssh = ['ssh', '-T', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30',
           '-o', 'ServerAliveCountMax=3', args.host, command]
    print(f'Opening one SSH connection to {args.host}; authenticate at the SSH prompt.', flush=True)
    print(f'Local transfer directory: {transfer}', flush=True)
    partial = transfer / 'inputs.tar.partial'
    error_log = transfer / 'ssh.stderr.log'
    try:
        with partial.open('xb') as stream:
            if runner is None:
                stream_ssh(ssh, input=remote_script(), stdout=stream, stderr_log=error_log)
            else:
                result = runner(ssh, input=remote_script(), stdout=stream, check=True)
                error_log.write_bytes(getattr(result, 'stderr', None) or b'')
    except subprocess.CalledProcessError as error:
        if not error_log.exists():
            message = error.stderr or b''
            error_log.write_bytes(message.encode('utf-8') if isinstance(message, str) else message)
        failure = dict(host=args.host, returncode=error.returncode, stderr_log=str(error_log),
                       partial_bytes=partial.stat().st_size, inputs_promoted=False, catalog_changed=False)
        (transfer / 'failure.json').write_bytes(builder.encoded(failure))
        raise RecoveryDownloadError(
            f'Albedo SSH/export exited with status {error.returncode}. '
            f'No inputs were promoted and the catalog is unchanged.\nError log: {error_log}') from None
    archive = transfer / 'inputs.tar'
    partial.rename(archive)
    return transfer


def receive(transfer, expected):
    transfer = Path(transfer).resolve(strict=True)
    config = read(transfer / 'request.json')
    if contract.identity(config['expected']) != contract.identity(expected):
        raise ValueError('Recovery request differs from the current frozen input contract')
    archive_path = transfer / 'inputs.tar'
    if archive_path.stat().st_size > config['max_bytes'] + 16*1024*1024:
        raise ValueError('Archive exceeds the configured transfer limit')
    with tarfile.open(archive_path, 'r:') as archive:
        items = archive.getmembers()
        if len({item.name for item in items}) != len(items) or any(not item.isfile() or item.issparse() for item in items):
            raise ValueError('Duplicate/nonregular/sparse archive member rejected')
        members = {contract.relative_path(item.name): item for item in items}
        if 'transfer.json' not in members or members['transfer.json'].size > 8*1024*1024:
            raise ValueError('Missing or oversized transfer receipt')
        receipt = json.loads(archive.extractfile(members['transfer.json']).read())
        if receipt['schema_version'] != 1 or receipt['request_sha256'] != contract.identity(config):
            raise ValueError('Transfer receipt does not match the SSH request')
        if len({item['path'] for item in receipt['files']}) != len(receipt['files']):
            raise ValueError('Duplicate transfer receipt path')
        declared = {contract.relative_path(item['path']): item for item in receipt['files']}
        if set(members) != set(declared) | {'transfer.json'}:
            raise ValueError('Archive members differ from declared transfer inventory')
        if sum(item['bytes'] for item in declared.values()) > config['max_bytes']:
            raise ValueError('Unpacked inputs exceed configured byte limit')
        for path, item in declared.items():
            if not isinstance(item['bytes'], int) or item['bytes'] <= 0 or members[path].size != item['bytes']:
                raise ValueError('Transfer size differs')
            if not re.fullmatch('[0-9a-f]{64}', item['sha256']):
                raise ValueError('Invalid transfer digest')
        def small_json(path):
            if path not in members or members[path].size > 8*1024*1024:
                raise ValueError('Missing or oversized ice/fold JSON')
            return json.loads(archive.extractfile(members[path]).read())
        ice = small_json('dynamic_ice/manifest.json')
        entries = contract.validate_ice(ice, expected)
        folds = [small_json(f'folds/fold_{i:02d}.json') for i in range(3)]
        contract.validate_folds(folds, expected, load_geometry())
        required = {'dynamic_ice/manifest.json'} | {f'folds/fold_{i:02d}.json' for i in range(3)}
        required |= {'dynamic_ice/' + entry['file'] for _, entry in entries}
        if set(declared) != required or receipt['ice_mask_id'] != ice['mask_id']:
            raise ValueError('Transfer is not exactly the required 39 masks, manifest and three folds')
        for _, entry in entries:
            if declared['dynamic_ice/' + entry['file']]['sha256'] != entry['sha256']:
                raise ValueError('Ice file receipt differs from original cache manifest')
        output = transfer / 'files'
        output.mkdir(exist_ok=True)
        for path, item in declared.items():
            target = contract.within(output, path)
            if target.exists():
                check_file(target, item)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + '.partial')
            digest = hashlib.sha256()
            with archive.extractfile(members[path]) as inp, partial.open('xb') as out:
                for block in iter(lambda: inp.read(8*1024*1024), b''):
                    out.write(block)
                    digest.update(block)
            if partial.stat().st_size != item['bytes'] or digest.hexdigest() != item['sha256']:
                raise ValueError(f'Transferred file checksum differs: {path}')
            partial.rename(target)
    return receipt, ice, folds


def verify_rasters(directory, ice, shared, expected):
    from geospatial_runtime import configure_rasterio_data
    runtime = configure_rasterio_data()
    if runtime['bundled_proj']:
        print('Using Rasterio bundled PROJ database: ' + runtime['proj_data'], flush=True)
    import numpy as np
    import rasterio as rio
    spec = importlib.util.spec_from_file_location('_albedo_raster_grid', ROOT / 'workflows/sequential_reconstruction/engine/source/utils/raster_grid.py')
    grid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grid)
    water_path = shared / 'paleo/modern/water_mask.tif'
    if sha(water_path) != expected['water_sha256']:
        raise ValueError('Local shared water mask differs from original ice source')
    counts = []
    with rio.open(water_path) as sea, rio.open(shared / 'paleo/modern/all_ENVI_ALA_masked.tif') as env:
        grid.assert_aligned(env, sea)
        if grid.grid_differences(ice['grid'], env):
            raise ValueError('Ice manifest grid differs from shared predictors')
        water = sea.read(1)
        if not np.isin(water, [0, 1]).all():
            raise ValueError('Invalid water mask values')
        land = water == 0
        del water
        for age, entry in contract.validate_ice(ice, expected):
            with rio.open(contract.within(directory / 'dynamic_ice', entry['file'])) as src:
                grid.assert_aligned(env, src)
                if src.count != 1 or src.dtypes != ('uint8',) or src.nodata != 255:
                    raise ValueError(f'Invalid cached raster schema at {age} BP')
                unknown = frozen = 0
                for _, window in src.block_windows(1):
                    a = src.read(1, window=window)
                    if not np.isin(a, [0, 1, 255]).all():
                        raise ValueError('Ice contains a nonbinary value')
                    row, col, h, w = int(window.row_off), int(window.col_off), int(window.height), int(window.width)
                    tile_land = land[row:row+h, col:col+w]
                    unknown += int(((a == 255) & tile_land).sum())
                    frozen += int(((a == 1) & tile_land).sum())
                if unknown:
                    raise ValueError(f'Unknown ice status on land at {age} BP')
                counts.append(dict(age_bp=age, ice_land_pixels=frozen, unknown_land_pixels=unknown))
            print(f'Verified original ice raster: {age} BP', flush=True)
    return counts


def verify_transfer(transfer, shared):
    expected = expected_contract()
    receipt, ice, folds = receive(transfer, expected)
    counts = verify_rasters(Path(transfer) / 'files', ice, shared, expected)
    report = dict(passed=True, files=len(receipt['files']), ice_ages=counts,
                  fold_geometry_sha256=[load_geometry().geometry_id(fold) for fold in folds],
                  request_sha256=receipt['request_sha256'], archive_sha256=sha(Path(transfer) / 'inputs.tar'),
                  policy='Original source bytes only; no ice/fold generation, training or remote writes')
    (Path(transfer) / 'verification.json').write_bytes(builder.encoded(report))
    return receipt


@contextmanager
def recovery_lock():
    path = ROOT / 'data/.albedo-recovery.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    token = dict(pid=os.getpid(), token=uuid.uuid4().hex)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(token, stream)
    try:
        yield
    finally:
        if path.exists() and read(path) == token:
            path.unlink()  # only this invocation's exclusive lock


def local_sources(args):
    if not args.version or not re.fullmatch('[A-Za-z0-9._-]+', args.version):
        raise ValueError('Choose a new --version, e.g. albedo-complete-v1')
    target = args.output / f'sequential-inputs-{args.version}.zip'
    installed = ROOT / 'data/packages' / f'sequential-inputs-{args.version}'
    if target.exists() or target.with_name(target.name+'.partial').exists() or installed.exists():
        raise FileExistsError('Archive/install version already exists; choose a fresh --version')
    _, current, _ = metadata(ROOT / 'data-packages/catalog.json', 'sequential-inputs')
    candidates = [args.existing_package] if args.existing_package else [
        ROOT / 'data/packages' / f'sequential-inputs-{current["package_version"]}', ROOT / 'data/packages/sequential-inputs']
    for candidate in candidates:
        if candidate and all((candidate / 'postprocessing' / name).is_file() for name in ('ne_50m_land.zip', 'ne_50m_land.source.json')):
            source = candidate / 'postprocessing'
            receipts = {item['path']: item for item in current['files']}
            for name in ('ne_50m_land.zip', 'ne_50m_land.source.json'):
                check_file(source / name, receipts['postprocessing/'+name])
            break
    else:
        raise FileNotFoundError('Install the existing sequential ZIP first, or set --existing-package to its extracted directory')
    probe = argparse.Namespace(shared_inputs=args.shared_inputs, sequential_source=args.sequential_source,
                               natural_earth_zip=source/'ne_50m_land.zip', natural_earth_source=source/'ne_50m_land.source.json')
    _, shared_missing, _, missing = builder.collect(probe)
    unexpected = [item for item in missing if item.get('path') not in (None, 'folds/fold_00.json', 'folds/fold_02.json', 'dynamic_ice/manifest.json')
                  and not str(item.get('path', '')).startswith('dynamic_ice/')]
    if shared_missing or unexpected:
        raise ValueError('Shared inputs or corrected observer labels are missing; restore the existing local packages/staging first')
    return source, installed


def rebuild(args, transfer, receipt, source, installed):
    directory = Path(transfer) / 'files'
    # Check every collision before promoting any file; never mix different caches.
    for item in receipt['files']:
        target = contract.within(args.sequential_source, item['path'])
        if target.exists():
            check_file(target, item)
    for item in receipt['files']:
        target = contract.within(args.sequential_source, item['path'])
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name+'.partial')
        with contract.within(directory, item['path']).open('rb') as inp, partial.open('xb') as out:
            import shutil
            shutil.copyfileobj(inp, out, length=8*1024*1024)
        check_file(partial, item)
        partial.rename(target)
    before = read(ROOT / 'data-packages/catalog.json')['packages']['shared-inputs']
    command = [sys.executable, str(ROOT / 'tools/build_data_packages.py'), '--shared-inputs', str(args.shared_inputs),
               '--sequential-source', str(args.sequential_source), '--natural-earth-zip', str(source/'ne_50m_land.zip'),
               '--natural-earth-source', str(source/'ne_50m_land.source.json'), '--output', str(args.output),
               '--sequential-only', '--version', args.version]
    subprocess.run(command, check=True)
    entry, manifest, _ = metadata(ROOT / 'data-packages/catalog.json', 'sequential-inputs')
    if not manifest['complete'] or manifest['missing']:
        raise ValueError('Rebuild did not produce a complete sequential package')
    if read(ROOT / 'data-packages/catalog.json')['packages']['shared-inputs'] != before:
        raise ValueError('Shared package unexpectedly changed')
    result = install('sequential-inputs', args.output / entry['archive']['filename'], installed,
                     catalog=ROOT / 'data-packages/catalog.json')
    result.update(version=args.version, transfer_directory=str(transfer), shared_package_unchanged=True,
                  training_runs=0, cluster_submissions=0, remote_writes=0)
    (Path(transfer) / 'completed.json').write_bytes(builder.encoded(result))
    (ROOT / 'data-packages/albedo-recovery.json').write_bytes(builder.encoded(result))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='plan', choices=['plan', 'fetch', 'verify', 'rebuild', 'run'])
    parser.add_argument('--host', default='lschild@albedo1.dmawi.de')
    parser.add_argument('--project', default=PROJECT)
    parser.add_argument('--remote-python', default=PROJECT+'/.venv/bin/python')
    parser.add_argument('--production-chain', default=PRODUCTION_CHAIN)
    parser.add_argument('--ice-source-plan', help='Explicit fallback source plan; bypasses production-chain discovery')
    parser.add_argument('--ice-manifest')
    parser.add_argument('--fold-dir')
    parser.add_argument('--max-transfer-mib', type=int, default=8192)
    parser.add_argument('--shared-inputs', type=Path, default=ROOT/'data/packages/shared-inputs')
    parser.add_argument('--sequential-source', type=Path, default=ROOT/'data/sequential-source')
    parser.add_argument('--existing-package', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'dist/data-packages')
    parser.add_argument('--transfer', type=Path)
    parser.add_argument('--version')
    args = parser.parse_args()
    if args.max_transfer_mib <= 0:
        parser.error('--max-transfer-mib must be positive')
    if args.action == 'plan':
        print(json.dumps(dict(host=args.host, remote=configuration(args), remote_writes=0,
                              files_to_read=43, note='Offline plan only. No SSH connection opened.'), indent=2))
        return
    if args.action in ('verify', 'rebuild') and not args.transfer:
        parser.error('--transfer is required for verify/rebuild')
    if args.action == 'fetch':
        print(download(args))
    elif args.action == 'verify':
        verify_transfer(args.transfer, args.shared_inputs)
        print('Original ice cache and all three fold files verified.')
    else:
        with recovery_lock():
            source, installed = local_sources(args)
            transfer = download(args) if args.action == 'run' else args.transfer
            receipt = verify_transfer(transfer, args.shared_inputs)
            rebuild(args, transfer, receipt, source, installed)


if __name__ == '__main__':
    try:
        main()
    except RecoveryDownloadError as error:
        print(f'Recovery stopped: {error}', file=sys.stderr)
        raise SystemExit(2)
