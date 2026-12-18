"""Read-only remote exporter. Invoked in memory by recover_albedo_inputs.py."""
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import tarfile

import albedo_input_contract as contract


def inventory(config, geometry):
    project = Path(config['project'])
    manifest = config.get('ice_manifest')
    registered = None
    chain_path = Path(config['production_chain']) if config.get('production_chain') else None
    if chain_path and chain_path.is_file():
        seal = contract.read(chain_path.with_name('chain.sha256.json'))
        chain_sha = contract.sha(chain_path)
        if chain_sha != seal['sha256'] or (config['expected'].get('production_chain_sha256')
                                         and chain_sha != config['expected']['production_chain_sha256']):
            raise ValueError('Original production-chain seal differs')
        chain = contract.read(chain_path)
        registered = chain['inventory']['ice_manifest_receipt']
        manifest = manifest or chain['inventory']['ice_manifest']
    if not manifest:
        source_plan = contract.read(config['ice_source_plan'])
        manifest = str(Path(source_plan['data_root']) / 'ice_masks/manifest.json')
    manifest = Path(manifest).resolve(strict=True)
    if registered and (manifest.stat().st_size != registered['bytes'] or contract.sha(manifest) != registered['sha256']):
        raise ValueError('Ice manifest differs from the original production-chain receipt')
    ice = contract.read(manifest)
    entries = contract.validate_ice(ice, config['expected'])
    folders = [Path(config['fold_dir'])] if config.get('fold_dir') else [project / name for name in (
        'data_tgs/prepared/selection_source/stage_1b_setup',
        'data_tgs/prepared/stage_1a/folds', 'data_tgs/prepared/pilot_five_ages')]
    candidates = []
    for folder in folders:
        paths = [folder / f'fold_{i:02d}.json' for i in range(3)]
        if not all(path.is_file() for path in paths):
            continue
        try:
            contract.validate_folds([contract.read(path) for path in paths], config['expected'], geometry)
        except (ValueError, KeyError) as error:
            if config.get('fold_dir'):
                raise ValueError(f'Explicit fold directory is incompatible: {folder}') from error
            continue
        candidates.append(paths)
    if not candidates:
        raise ValueError('Original three-fold setup not found; supply --fold-dir. No replacement folds will be generated.')
    candidate_details = [dict(directory=str(paths[0].parent),
                              geometry_sha256=[geometry.geometry_id(contract.read(p)) for p in paths],
                              file_sha256=[contract.sha(p) for p in paths]) for paths in candidates]
    fingerprints = {tuple(item['geometry_sha256']) for item in candidate_details}
    if len(fingerprints) != 1:
        details = '\n'.join(item['directory'] + ': ' + ', '.join(
            f'fold_{i:02d}={digest}' for i, digest in enumerate(item['geometry_sha256']))
            for item in candidate_details)
        raise ValueError('Multiple different original-fold geometries; specify --fold-dir explicitly.\n' + details)
    if len(candidates) > 1:
        print(f'Found {len(candidates)} copies with identical fold geometry; using {candidates[0][0].parent}',
              file=sys.stderr, flush=True)
    selected = [('dynamic_ice/manifest.json', manifest)]
    for age, entry in entries:
        path = contract.within(manifest.parent, entry['file'])
        if not path.is_file() or contract.sha(path) != entry['sha256']:
            raise ValueError(f'Cached ice file is missing or changed: {age} BP')
        selected.append(('dynamic_ice/' + entry['file'], path))
    selected += [(f'folds/fold_{i:02d}.json', path.resolve(strict=True)) for i, path in enumerate(candidates[0])]
    files = [dict(path=name, source=str(path), bytes=path.stat().st_size, sha256=contract.sha(path))
             for name, path in selected]
    if sum(item['bytes'] for item in files) > config['max_bytes']:
        raise ValueError('Transfer exceeds configured byte limit')
    return dict(schema_version=1, request_sha256=contract.identity(config), files=files,
                ice_mask_id=ice['mask_id'], exported_utc=datetime.now(timezone.utc).isoformat(),
                fold_selection=dict(selected_directory=str(candidates[0][0].parent), candidates=candidate_details,
                                    comparison='All three fold geometries; metadata byte differences do not change partitions'))


class CheckedReader:
    def __init__(self, stream):
        import hashlib
        self.stream, self.digest = stream, hashlib.sha256()
        self.count = 0

    def read(self, size):
        block = self.stream.read(size)
        self.digest.update(block)
        self.count += len(block)
        return block


def export(config, output, geometry):
    receipt = inventory(config, geometry)  # all checks happen before the first output byte
    payload = (json.dumps(receipt, indent=2) + '\n').encode()
    with tarfile.open(fileobj=output, mode='w|', format=tarfile.PAX_FORMAT) as archive:
        info = tarfile.TarInfo('transfer.json')
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        for item in receipt['files']:
            print('Reading ' + item['path'], file=sys.stderr, flush=True)
            path = Path(item['source'])
            before = path.stat()
            info = tarfile.TarInfo(item['path'])
            info.size, info.mode = item['bytes'], 0o644
            with path.open('rb') as stream:
                checked = CheckedReader(stream)
                archive.addfile(info, checked)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or \
               checked.count != item['bytes'] or checked.digest.hexdigest() != item['sha256']:
                raise ValueError(f'Source changed while streaming: {path}')


if __name__ == '__main__':
    import _albedo_geometry
    export(CONFIG, sys.stdout.buffer, _albedo_geometry)
