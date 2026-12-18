"""Prepare ten independent D snapshots. Preparation never submits jobs."""
import argparse
import json
import shutil
import traceback
from pathlib import Path
from types import SimpleNamespace

from core import HERE, identity, read, save, sha
from policy import AGES, SERIES, MODEL, STEPS, NORMAL, REDUCED
from support import receipt, check_receipt, inventory, anchor_confidence
import experiment as engine


def seal_plan(target, plan):
    save(target / 'control/plan.json', plan)
    save(target / 'control/plan.sha256.json', dict(sha256=sha(target / 'control/plan.json')))


def load_suite(suite):
    engine.verify_bundle()
    suite = Path(suite).resolve(strict=True)
    path = suite / 'control/snapshots.json'
    design = read(path)
    if sha(path) != read(suite / 'control/snapshots.sha256.json')['sha256']:
        raise ValueError('Frozen snapshot design changed')
    if design['bundle_manifest_sha256'] != sha(HERE / 'manifest.json'):
        raise ValueError('Snapshot code changed')
    if design['ages'] != AGES or design['series'] != SERIES or design['steps'] != STEPS:
        raise ValueError('Snapshot design changed')
    expected = [(s, a) for s in SERIES for a in AGES]
    if [(t['series'], t['age_bp']) for t in design['tasks']] != expected:
        raise ValueError('Unexpected task ordering')
    return suite, design


def validate_plan(suite, design, task):
    target = suite / 'fits' / task['series'] / str(task['age_bp'])
    expected = target / 'control/plan.json'
    if Path(task['plan']['path']).resolve() != expected.resolve():
        raise ValueError('Task plan escaped its fit directory')
    check_receipt(task['plan'])
    _, plan = engine.load_run(target)
    if (plan['steps'] != STEPS or plan.get('warm_checkpoint') or plan['source_checkpoint_used']
            or plan['previous_age_bp'] != 0 or plan['inputs']['previous'] != plan['inputs']['modern']
            or plan['models'] != engine.specs(task['age_bp'])
            or plan['series'] != task['series'] or plan['age_bp'] != task['age_bp']):
        raise ValueError('Snapshot policy differs from frozen design')
    if plan['classes'] != design['classes'] or plan['input_classes'] != design['input_classes']:
        raise ValueError('Frozen vocabulary differs')
    return target, plan


def prepare(args):
    engine.verify_bundle()
    roots = dict(normal=args.normal_labels.resolve(strict=True),
                 large_basins=args.reduced_labels.resolve(strict=True))
    if roots['normal'] == roots['large_basins']:
        raise ValueError('Normal and reduced labels must be separate sources')
    inventories = {}
    for series in SERIES:
        options = SimpleNamespace(**dict(vars(args), label_root=roots[series]))
        inventories[series] = inventory(options, AGES)
    canonical = inventories['normal']
    for inv in inventories.values():
        if set(inv['classes']) != set(canonical['classes']):
            raise ValueError('Label series have different class sets; resolve explicitly')
        if set(inv['input_classes']) != set(canonical['input_classes']):
            raise ValueError('Input vocabulary differs between label series')
    suite = args.suite.resolve()
    for root in [*roots.values(), args.historical_inputs.resolve(), Path(canonical['ice_manifest']).parent]:
        if suite == root or suite.is_relative_to(root) or root.is_relative_to(suite):
            raise ValueError('Suite must be isolated from source data')
    suite.mkdir(parents=True, exist_ok=False)
    shutil.copytree(HERE, suite / 'control', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (suite / 'inputs').mkdir()
    (suite / 'logs').mkdir()
    modern = args.historical_inputs.resolve() / 'paleo/modern/ALA_reclass.tif'
    confidence = suite / 'inputs/modern_anchor_confidence.tif'
    anchor_confidence(modern, args.historical_inputs / 'paleo/modern/water_mask.tif', confidence)
    tasks = []
    for series in SERIES:
        for i, age in enumerate(AGES):
            target = suite / 'fits' / series / str(age)
            options = SimpleNamespace(age=age, previous_age=0, suite=target,
                labels=roots[series] / f'LCov_{age}/vote_counts_new.tif',
                mapping=roots[series] / f'LCov_{age}/band_classes_new.csv', label_root=roots[series],
                historical_inputs=args.historical_inputs, previous=modern, confidence=confidence,
                ice_manifest=Path(canonical['ice_manifest']), ice_source_plan=None,
                observation_polarity='positive', seed=engine.SEED, synthetic=bool(args.synthetic),
                expected_classes=canonical['classes'], input_classes=canonical['input_classes'])
            engine.prepare(options)
            plan = read(target / 'control/plan.json')
            for key in ['labels', 'mapping', 'dynamic_ice']:
                if plan['input_receipts'][key] != inventories[series]['ages'][i][key]:
                    raise ValueError('Source changed during preparation')
            plan['series'] = series
            seal_plan(target, plan)
            tasks.append(dict(index=len(tasks), series=series, age_bp=age,
                              plan=receipt(target / 'control/plan.json')))
    # Partition the union of eligible windows by coordinate. Shared geography never
    # switches between train/validation just because a label set loses a tile.
    import torch
    partitions = {}
    for age in AGES:
        paired = [t for t in tasks if t['age_bp'] == age]
        plans = [read(t['plan']['path']) for t in paired]
        windows = sorted({tuple(w) for p in plans for w in p['windows']})
        generator = torch.Generator().manual_seed(engine.SEED)
        order = torch.randperm(len(windows), generator=generator).tolist()
        nval = max(1, int(len(windows) * .1))
        validation = {windows[i] for i in order[-nval:]}
        partition = dict(windows=windows, validation_windows=sorted(validation), seed=engine.SEED)
        partitions[str(age)] = partition
        for task, plan in zip(paired, plans):
            plan['train_indices'] = [i for i, w in enumerate(plan['windows']) if tuple(w) not in validation]
            plan['validation_indices'] = [i for i, w in enumerate(plan['windows']) if tuple(w) in validation]
            if not plan['train_indices'] or not plan['validation_indices']:
                raise ValueError(f'Empty train/validation partition: {task["series"]}, {age}; resolve explicitly')
            plan['split_policy'] = 'shared seeded 90/10 partition of union eligible tile coordinates; exploratory'
            plan['paired_partition_sha256'] = identity(partition)
            target = Path(task['plan']['path']).parent.parent
            seal_plan(target, plan)
            task['plan'] = receipt(target / 'control/plan.json')
    design = dict(version=1, ages=AGES, series=SERIES, model=MODEL, steps=STEPS,
        sparse_reduction=False, warm_start=False, synthetic=bool(args.synthetic),
        classes=canonical['classes'], input_classes=canonical['input_classes'],
        tasks=tasks, inventories=inventories, partitions=partitions,
        initialization='fresh weights and AdamW; modern ALA anchor at every age; no reconstructed feedback',
        primary_inference='gaussian_overlap128', diagnostics_per_fit=4,
        resources=dict(jobs=10, gpus_per_job=1, cpus=8, mem_gb=64, hours_per_job=12, max_gpu_hours=120),
        bundle_manifest_sha256=sha(HERE / 'manifest.json'))
    save(suite / 'control/snapshots.json', design)
    save(suite / 'control/snapshots.sha256.json', dict(sha256=sha(suite / 'control/snapshots.json')))
    print(json.dumps(dict(prepared=str(suite), fits=10, submitted=False), indent=2))
    return suite, design


def verify(suite, require_preflight=False):
    suite, design = load_suite(suite)
    for inv in design['inventories'].values():
        check_receipt(inv['ice_manifest_receipt'])
    for task in design['tasks']:
        target, plan = validate_plan(suite, design, task)
        if require_preflight:
            pre = read(target / 'control/runtime-preflight.json')
            if not pre['passed'] or pre['plan_sha256'] != sha(target / 'control/plan.json'):
                raise ValueError('Missing or changed real-input preflight')
    return suite, design


def preflight(args):
    suite, design = verify(args.suite)
    for task in design['tasks']:
        target = suite / 'fits' / task['series'] / str(task['age_bp'])
        engine.preflight(SimpleNamespace(suite=target))
    save(suite / 'control/snapshot-preflight.json', dict(passed=True,
        design_sha256=sha(suite / 'control/snapshots.json'), fits=len(design['tasks']), optimizer_updates=0))


def run_task(suite, index, device, *, test_factory=None, test_steps=None):
    suite, design = load_suite(suite)
    if not 0 <= index < len(design['tasks']):
        raise ValueError('Array index out of range')
    if (test_factory is not None or test_steps is not None) and not design['synthetic']:
        raise ValueError('Test overrides forbidden for scientific fits')
    task = design['tasks'][index]
    target, plan = validate_plan(suite, design, task)
    pre = read(target / 'control/runtime-preflight.json')
    if not pre['passed'] or pre['plan_sha256'] != sha(target / 'control/plan.json'):
        raise ValueError('Preflight required before training')
    try:
        return engine.execute(target, plan, plan['models'][0], device,
                              test_factory=test_factory, test_steps=test_steps)
    except FileExistsError:
        # A duplicate invocation must not mark an earlier successful fit failed.
        raise
    except BaseException:
        save(target / 'failed.json', dict(traceback=traceback.format_exc()))
        raise


def worker(args):
    import torch
    _, design = load_suite(args.suite)
    if design['synthetic']:
        raise ValueError('Synthetic suite cannot run on cluster')
    if not torch.cuda.is_available():
        raise ValueError('Allocated CUDA GPU required')
    run_task(args.suite, args.index, torch.device('cuda'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--normal-labels', type=Path, default=Path(NORMAL))
    p.add_argument('--reduced-labels', type=Path, default=Path(REDUCED))
    p.add_argument('--historical-inputs', type=Path, default=Path(engine.HISTORICAL))
    p.add_argument('--ice-manifest', type=Path)
    p.add_argument('--ice-source-plan', type=Path, default=Path(engine.ICE_SOURCE_PLAN))
    p.set_defaults(synthetic=False)
    for name in ['verify', 'preflight', 'worker']:
        p = sub.add_parser(name)
        p.add_argument('--suite', type=Path, required=True)
        if name == 'worker':
            p.add_argument('--index', type=int, required=True)
    args = parser.parse_args()
    if args.action == 'verify':
        verify(args.suite, require_preflight=True)
    else:
        globals()[args.action](args)


if __name__ == '__main__':
    main()
