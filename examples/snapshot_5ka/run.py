"""Prepare, check and train a standalone version D snapshot at 5000 BP."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]


def load_engine(folder):
    sys.path.insert(0, str(folder))
    import experiment
    experiment.verify_bundle()
    return experiment


def prepare(historical, suite):
    import numpy as np
    import rasterio as rio
    from rasterio.windows import Window
    import torch

    engine = load_engine(ROOT / 'examples/snapshot_5ka/engine')
    from core import aligned, compute_tiles, mapping, read, save, sha
    from utils.dist_matrix2 import load_distance_csv, build_aligned_distance

    historical = historical.resolve(strict=True)
    suite = suite.resolve()
    if suite.exists():
        raise FileExistsError(suite)
    if suite.is_relative_to(historical) or historical.is_relative_to(suite):
        raise ValueError('Run directory must be separate from historical inputs')
    label_dir = ROOT / 'examples/snapshot_5ka/data/observer_labels/LCov_5000'
    inputs = dict(labels=str(label_dir / 'vote_counts_new.tif'),
                  mapping=str(label_dir / 'band_classes_new.csv'),
                  environment=str(historical / 'paleo/modern/all_ENVI_ALA_masked.tif'),
                  modern=str(historical / 'paleo/modern/ALA_reclass.tif'),
                  water=str(historical / 'paleo/modern/water_mask.tif'),
                  stats=str(historical / 'history/climate_stats.npz'),
                  distance=str(historical / 'helpers/LC_complete.csv'),
                  ice=str(ROOT / 'examples/snapshot_5ka/data/prescribed_ice_5000.tif'))
    inputs = {key: str(Path(path).resolve(strict=True)) for key, path in inputs.items()}
    original = read(ROOT / 'examples/snapshot_5ka/engine/reference/historical-input-manifest.json')['files']
    source_files = read(ROOT / 'provenance/sources.json')['files']
    receipts = {}
    for key, value in inputs.items():
        path = Path(value)
        print(f'Checking {key}: {path.name}', flush=True)
        digest = sha(path)
        if key in ('environment', 'modern', 'water', 'stats', 'distance'):
            expected = original[path.relative_to(historical).as_posix()]['sha256']
        else:
            expected = source_files[path.relative_to(ROOT).as_posix()]['sha256']
        if digest != expected:
            raise ValueError(f'Input differs from frozen source: {key}')
        receipts[key] = dict(path=str(path), bytes=path.stat().st_size, sha256=digest)
    raw_codes, observation_band = mapping(inputs['mapping'])
    classes = [code for code in raw_codes if code != '220']
    if len(classes) != 14:
        raise ValueError('Expected the corrected 14-class D output schema')
    input_codes = set(classes) | {'220'}
    windows = []
    counts = dict(eligible_pixels=0, observed_ice_pixels=0, raw_ice_votes_on_ice_free_land=0)
    with rio.open(inputs['environment']) as reference:
        if reference.count != 12:
            raise ValueError('Exactly 12 environmental predictors required')
        grid = dict(width=reference.width, height=reference.height, crs=str(reference.crs),
                    transform=list(reference.transform))
        for key in ('labels', 'modern', 'water', 'ice'):
            with rio.open(inputs[key]) as src:
                aligned(reference, src)
                if src.count != (observation_band if key == 'labels' else 1):
                    raise ValueError(f'Unexpected band count: {key}')
        with rio.open(inputs['water']) as sea, rio.open(inputs['ice']) as ice:
            water = sea.read(1)
            if not np.isin(water, [0, 1]).all():
                raise ValueError('Water must be binary and known')
            land = water == 0
            del water
            frozen = ice.read(1)
            if not np.isin(frozen, [0, 1]).all():
                raise ValueError('Prescribed ice must be binary and known')
        bands = [raw_codes.index(code) + 1 for code in classes]
        with rio.open(inputs['labels']) as labels:
            for win in compute_tiles(reference.width, reference.height, tile=256, overlap=0):
                row, col, h, w = int(win.row_off), int(win.col_off), int(win.height), int(win.width)
                land_tile = land[row:row+h, col:col+w]
                ice_tile = frozen[row:row+h, col:col+w]
                votes = labels.read(bands, window=win).astype(np.float32)
                if not np.isfinite(votes).all() or (votes < 0).any():
                    raise ValueError('Invalid observer votes')
                observed = labels.read(observation_band, window=win) > 0
                eligible = observed & land_tile & (ice_tile == 0) & (votes.sum(0) > 0)
                counts['eligible_pixels'] += int(eligible.sum())
                counts['observed_ice_pixels'] += int((observed & land_tile & (ice_tile == 1)).sum())
                ice_votes = labels.read(raw_codes.index('220') + 1, window=win)
                counts['raw_ice_votes_on_ice_free_land'] += int(((ice_votes > 0) & land_tile & (ice_tile == 0)).sum())
                if land_tile.mean() >= .05 and eligible.sum() >= 10:
                    windows.append([col, row, w, h])
        if len(windows) < 10:
            raise ValueError('Need at least ten eligible tiles for the saved 90/10 partition')
        suite.mkdir(parents=True, exist_ok=False)
        (suite / 'inputs').mkdir()
        anchor = suite / 'inputs/modern_anchor_confidence.tif'
        with rio.open(inputs['modern']) as modern:
            profile = modern.profile.copy()
            profile.update(dtype='float32', nodata=-1, compress='deflate', tiled=True,
                           blockxsize=512, blockysize=512, count=1)
            with rio.open(anchor, 'w', **profile) as dst:
                for row in range(0, reference.height, 512):
                    h = min(512, reference.height-row)
                    win = Window(0, row, reference.width, h)
                    values = modern.read(1, window=win)
                    valid = land[row:row+h] & np.isfinite(values) & (values != 255) & (values != -1)
                    if modern.nodata is not None:
                        valid &= values != modern.nodata
                    codes = np.unique(values[valid])
                    if np.any(codes != np.floor(codes)) or np.any((codes < 0) | (codes >= 255)):
                        raise ValueError('Invalid modern map codes')
                    input_codes.update(str(int(code)) for code in codes)
                    # Modern-map ice exclusions match the archived snapshot anchor rule.
                    dst.write(np.where(valid & (values != 220), 1., -1.).astype('float32'), 1, window=win)
                dst.update_tags(policy='constant 1 on valid ice-free modern land, otherwise -1; not model confidence')
    del land, frozen
    with np.load(inputs['stats']) as stats:
        mean, std = stats['mean'], stats['std']
    if mean.shape != (12,) or std.shape != (12,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Invalid historical climate normalization')
    distances = load_distance_csv(inputs['distance'])
    if set(classes) - set(distances.index) or set(classes) - set(distances.columns):
        raise ValueError('Missing class in distance matrix')
    distance = build_aligned_distance(distances, classes, normalize=True)
    if not np.isfinite(distance.values).all():
        raise ValueError('Invalid class distances')
    torch.manual_seed(engine.SEED)
    order = torch.randperm(len(windows)).tolist()
    nval = int(len(windows) * .1)
    inputs['previous'] = inputs['modern']
    receipts['previous'] = dict(receipts['modern'])
    inputs['confidence'] = str(anchor)
    receipts['confidence'] = dict(path=str(anchor), bytes=anchor.stat().st_size, sha256=sha(anchor))
    plan = dict(version=3, age_bp=5000, previous_age_bp=0, seed=engine.SEED,
                tile=256, steps=1500, batch_size=8, gaussian_sigma=64.,
                inputs=inputs, input_receipts=receipts, classes=classes, raw_label_classes=raw_codes,
                input_classes=classes + sorted(input_codes - set(classes), key=int),
                mean=mean.tolist(), std=std.tolist(), distance=distance.values.tolist(), grid=grid,
                windows=windows, train_indices=order[:-nval], validation_indices=order[-nval:],
                statistics_indices=list(range(len(windows))), observation_positive=True,
                label_report=counts, models=engine.specs(5000),
                inference=[dict(method=m, overlap=o) for m in ['legacy', 'gaussian'] for o in [64, 128]],
                split_policy='seeded legacy random 90/10; exploratory snapshot, not spatial validation',
                bundle_manifest_sha256=sha(ROOT / 'examples/snapshot_5ka/engine/manifest.json'),
                synthetic=False, source_checkpoint_used=False, warm_checkpoint=None,
                budget_policy='fixed 1500 updates; sparse reduction disabled; final-step checkpoint',
                initialization_policy='fresh weights/AdamW; modern anchor at 5000 BP',
                ice_policy='frozen prescribed dynamic/modern ice recovered from raw D map code 220; no learned categories used',
                fixed_off=['warm_start', 'HNM', 'rare_boost', 'distance_loss', 'rare_oversample',
                           'rare_specialist', 'rare_centered_windows', 'F1_confidence', 'ensemble'])
    shutil.copytree(ROOT / 'examples/snapshot_5ka/engine', suite / 'control',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (suite / 'results').mkdir()
    (suite / 'logs').mkdir()
    save(suite / 'control/plan.json', plan)
    save(suite / 'control/plan.sha256.json', dict(sha256=sha(suite / 'control/plan.json')))
    save(suite / 'control/snapshot-preparation.json', dict(
        adapter_sha256=sha(Path(__file__)), checkpoint_dependencies=0,
        eligible_tiles=len(windows), training_tiles=len(order)-nval, validation_tiles=nval,
        channels=12+2*len(plan['input_classes']), classes=len(classes), labels=counts))
    print(json.dumps(read(suite / 'control/snapshot-preparation.json'), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cmd = sub.add_parser('prepare')
    cmd.add_argument('--historical-inputs', type=Path, required=True)
    cmd.add_argument('--suite', type=Path, required=True)
    for name in ('preflight', 'run'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--suite', type=Path, required=True)
        if name == 'run':
            cmd.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.historical_inputs, args.suite)
        return
    suite = args.suite.resolve(strict=True)
    engine = load_engine(suite / 'control')
    # preflight verifies all receipts internally; avoid hashing the multi-GB
    # predictors twice in that path.
    print('Checking frozen snapshot inputs...', flush=True)
    if args.command == 'preflight':
        plan = engine.read(suite / 'control/plan.json')
    else:
        suite, plan = engine.load_run(suite)
    if plan['age_bp'] != 5000 or plan['previous_age_bp'] != 0 or plan.get('warm_checkpoint'):
        raise ValueError('Not a standalone 5 ka snapshot')
    if plan['inputs']['previous'] != plan['inputs']['modern'] or plan['steps'] != 1500:
        raise ValueError('Snapshot initialization or budget differs')
    if args.command == 'preflight':
        engine.preflight(argparse.Namespace(suite=suite))
    else:
        from core import read, sha
        from unittest.mock import patch
        import torch
        preflight = read(suite / 'control/runtime-preflight.json')
        if not preflight['passed'] or preflight['plan_sha256'] != sha(suite / 'control/plan.json'):
            raise ValueError('Successful preflight of the current plan required')
        # The archived dataset class is created dynamically and cannot be pickled
        # by Windows/spawn workers. Keep loading in the training process; model,
        # optimizer, sampling, loss and update budget are unchanged.
        original_loader = engine.load_legacy

        def load_with_local_loader(*positional, **options):
            old = original_loader(*positional, **options)
            original_train = old.train_one_slice

            def train(*train_args, **train_options):
                train_options['num_workers'] = 0
                return original_train(*train_args, **train_options)

            old.train_one_slice = train
            return old

        with patch.object(engine, 'load_legacy', load_with_local_loader):
            engine.execute(suite, plan, plan['models'][0], torch.device(args.device))


if __name__ == '__main__':
    main()
