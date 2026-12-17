"""Package and replay the completed D production runtime at 5 ka."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

AGE = 5000
MODEL = 'D_swept_onehot'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked(path, receipt):
    path = Path(path).resolve(strict=True)
    if path.stat().st_size != receipt['bytes'] or sha(path) != receipt['sha256']:
        raise ValueError(f'File differs from receipt: {path}')
    return path


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError(f'Unsafe package path: {relative}')
    return path


def validate_plan(plan):
    if plan['age_bp'] != AGE or plan['previous_age_bp'] != 4500:
        raise ValueError('Require 5000 BP with a 4500 BP predecessor')
    if [m['id'] for m in plan['models']] != [MODEL]:
        raise ValueError('Require the production D runtime, not a template or fold')
    if plan.get('template_only') or plan.get('synthetic') or not plan.get('warm_checkpoint'):
        raise ValueError('Require a bound, real, sequential production runtime')
    if plan['chain_binding']['model'] != MODEL or plan['chain_binding']['age_bp'] != AGE:
        raise ValueError('Wrong chain binding')


def export(runtime, destination):
    runtime = Path(runtime).resolve(strict=True)
    destination = Path(destination).resolve()
    if destination.is_relative_to(runtime) or runtime.is_relative_to(destination):
        raise ValueError('Package must be separate from runtime')
    plan_path = runtime / 'control/plan.json'
    plan = read(plan_path)
    validate_plan(plan)
    if sha(plan_path) != read(runtime / 'control/plan.sha256.json')['sha256']:
        raise ValueError('Frozen plan hash differs')
    control = runtime / 'control'
    if sha(control / 'manifest.json') != plan['bundle_manifest_sha256']:
        raise ValueError('Engine manifest differs from frozen plan')
    done_path = runtime / f'results/{MODEL}/completed.json'
    done = read(done_path)
    chain_done = read(runtime / 'chain-completed.json')
    if chain_done['plan_sha256'] != sha(plan_path):
        raise ValueError('Chain completion does not match runtime plan')
    if checked(done_path, chain_done['result']) != Path(chain_done['result']['path']).resolve():
        raise ValueError('Wrong chain completion result')
    if done['id'] != MODEL:
        raise ValueError('Wrong final checkpoint model')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'engine').mkdir()
    (destination / 'inputs').mkdir()
    (destination / 'records').mkdir()
    files = {}

    def put(source, relative, receipt=None):
        source = Path(source).resolve(strict=True)
        if receipt is not None:
            checked(source, receipt)
        target = inside(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        source_hash = sha(source)
        shutil.copyfile(source, target)
        if sha(target) != source_hash:
            raise ValueError(f'Copy verification failed: {relative}')
        files[relative] = {'bytes': target.stat().st_size, 'sha256': source_hash}
        return relative

    manifest = read(control / 'manifest.json')
    for relative, expected in manifest['files'].items():
        source = inside(control, relative)
        if sha(source) != expected:
            raise ValueError(f'Frozen engine file differs: {relative}')
        put(source, 'engine/' + relative)
    put(control / 'manifest.json', 'engine/manifest.json')
    inputs = {}
    for key, source in plan['inputs'].items():
        rec = plan['input_receipts'][key]
        if Path(source).resolve() != Path(rec['path']).resolve():
            raise ValueError(f'Input path/receipt mismatch: {key}')
        inputs[key] = put(source, f'inputs/{key}{Path(source).suffix}', rec)
    warm = plan['warm_checkpoint']
    warm_rel = put(warm['path'], 'inputs/predecessor_4500.pt', warm)
    final = Path(done['checkpoint'])
    if final.resolve() != (runtime / f'results/{MODEL}/training/unet_LCov5000_chain_final.pt').resolve():
        raise ValueError('Final checkpoint path escaped runtime')
    if sha(final) != done['checkpoint_sha256']:
        raise ValueError('Final checkpoint differs from completion')
    final_rel = put(final, 'inputs/final_5000.pt')
    put(plan_path, 'records/original_plan.json')
    put(done_path, 'records/completed.json')
    put(runtime / 'chain-completed.json', 'records/chain-completed.json')
    put(runtime / f'results/{MODEL}/checkpoint-provenance.json', 'records/checkpoint-provenance.json')
    record = dict(version=1, age_bp=AGE, model=MODEL, inputs=inputs,
                  warm_checkpoint=warm_rel, final_checkpoint=final_rel, files=files,
                  source_plan_sha256=sha(plan_path), source_runtime=str(runtime))
    write(destination / 'package.json', record)
    verify(destination)
    print(f'Exported {len(files)} verified files to {destination}')


def verify(package):
    package = Path(package).resolve(strict=True)
    meta = read(package / 'package.json')
    if meta['version'] != 1 or meta['age_bp'] != AGE or meta['model'] != MODEL:
        raise ValueError('Unsupported package identity')
    for relative, receipt in meta['files'].items():
        checked(inside(package, relative), receipt)
    required = list(meta['inputs'].values()) + [meta['warm_checkpoint'], meta['final_checkpoint'],
                                               'records/original_plan.json', 'engine/manifest.json']
    if any(relative not in meta['files'] for relative in required):
        raise ValueError('Package references an unregistered file')
    plan = read(package / 'records/original_plan.json')
    validate_plan(plan)
    if sha(package / 'records/original_plan.json') != meta['source_plan_sha256']:
        raise ValueError('Source plan identity differs')
    if set(meta['inputs']) != set(plan['inputs']):
        raise ValueError('Packaged input keys differ from plan')
    for key, relative in meta['inputs'].items():
        rec = plan['input_receipts'][key]
        if any(meta['files'][relative][k] != rec[k] for k in ('bytes', 'sha256')):
            raise ValueError(f'Packaged input differs from original plan: {key}')
    for key in ('bytes', 'sha256'):
        if meta['files'][meta['warm_checkpoint']][key] != plan['warm_checkpoint'][key]:
            raise ValueError('Predecessor checkpoint identity differs')
    completed = read(package / 'records/completed.json')
    if meta['files'][meta['final_checkpoint']]['sha256'] != completed['checkpoint_sha256']:
        raise ValueError('Final checkpoint identity differs')
    manifest_path = package / 'engine/manifest.json'
    if sha(manifest_path) != plan['bundle_manifest_sha256']:
        raise ValueError('Engine manifest identity differs')
    for relative, expected in read(manifest_path)['files'].items():
        if sha(inside(package / 'engine', relative)) != expected:
            raise ValueError(f'Engine source differs: {relative}')
    return meta, plan


def relocate(package, output, meta, original):
    package, output = Path(package).resolve(), Path(output).resolve()
    if output.is_relative_to(package) or package.is_relative_to(output):
        raise ValueError('Output must be separate from data package')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(package / 'engine', output / 'control')
    plan = copy.deepcopy(original)
    plan['inputs'] = {key: str(inside(package, relative)) for key, relative in meta['inputs'].items()}
    plan['input_receipts'] = {
        key: dict(path=path, **meta['files'][meta['inputs'][key]]) for key, path in plan['inputs'].items()}
    plan['warm_checkpoint'] = dict(path=str(inside(package, meta['warm_checkpoint'])),
                                   **meta['files'][meta['warm_checkpoint']])
    plan['replay_source_plan_sha256'] = meta['source_plan_sha256']
    write(output / 'control/plan.json', plan)
    write(output / 'control/plan.sha256.json', {'sha256': sha(output / 'control/plan.json')})
    return plan


def replay(package, output, mode, device):
    meta, original = verify(package)
    output = Path(output).resolve()
    plan = relocate(package, output, meta, original)
    sys.path.insert(0, str(output / 'control'))
    import torch
    import experiment as engine
    from core import load_legacy, save
    spec = plan['models'][0]
    device = torch.device(device)
    engine.load_run(output)
    # Preflight uses real archived source/data and performs no optimizer updates.
    engine.preflight(argparse.Namespace(suite=output))
    if mode == 'train':
        engine.execute(output, plan, spec, device)
    else:
        from inference import infer
        old = load_legacy(plan, spec, output / 'adapter')
        checkpoint = inside(package, meta['final_checkpoint'])
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
        cfg = payload['config']
        if cfg['timeslice'] != AGE or cfg['classes'] != plan['classes'] or cfg['n_input_bands'] != old.N_INPUT_BANDS_CHAIN:
            raise ValueError('Final checkpoint age/schema differs')
        model = old.UNet(in_ch=old.N_INPUT_BANDS_CHAIN, classes=len(plan['classes']), base=64).to(device)
        model.load_state_dict(payload['model_state_dict'], strict=True)
        result = infer(model, old, plan, spec, output / 'inference', 'gaussian', 128, device)
        result['checkpoint_sha256'] = sha(checkpoint)
        save(output / 'completed.json', result)
    save(output / 'replay.json', dict(mode=mode, source_plan_sha256=meta['source_plan_sha256'],
                                     torch=torch.__version__, python=sys.version, device=str(device)))


def compare(actual, expected):
    import numpy as np
    import rasterio as rio
    with rio.open(actual) as a, rio.open(expected) as b:
        if (a.width, a.height, a.count, a.crs, a.transform, a.nodata) != (b.width, b.height, b.count, b.crs, b.transform, b.nodata):
            raise ValueError('Raster grids or nodata differ')
        different = total = 0
        for _, window in b.block_windows(1):
            aa, bb = a.read(window=window), b.read(window=window)
            different += int(np.count_nonzero(aa != bb))
            total += aa.size
    print(json.dumps(dict(different_pixels=different, total_pixels=total)))
    if different:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    exp = sub.add_parser('export')
    exp.add_argument('--runtime', type=Path, required=True)
    exp.add_argument('--destination', type=Path, required=True)
    for name in ('verify', 'infer', 'train'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--package', type=Path, required=True)
        if name != 'verify':
            cmd.add_argument('--output', type=Path, required=True)
            cmd.add_argument('--device', default='cuda')
    cmd = sub.add_parser('compare')
    cmd.add_argument('--actual', type=Path, required=True)
    cmd.add_argument('--expected', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.runtime, args.destination)
    elif args.command == 'verify':
        verify(args.package)
        print('Package verified')
    elif args.command == 'compare':
        compare(args.actual, args.expected)
    else:
        replay(args.package, args.output, args.command, args.device)


if __name__ == '__main__':
    main()
