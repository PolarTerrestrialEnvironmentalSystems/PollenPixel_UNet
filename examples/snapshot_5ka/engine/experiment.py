"""Cold independent D snapshot fit engine. Entry point: snapshots.py."""
import argparse
import csv
import gc
import json
import os
import platform
import random
import shutil
import sys
import traceback
import tempfile
from pathlib import Path

from core import HERE, Tiles, aligned, identity, load_legacy, mapping, read, save, sha
from policy import modern_influence

HISTORICAL = '/albedo/work/projects/p_landcoverUNET/unet/runs/pure_legacy_10000_20261209_161441_Ee0Wu2/control/inputs'
LABEL_ROOT = '/albedo/work/projects/p_landcoverUNET/unet/data/observer_labels_corrected_20261210'
ICE_SOURCE_PLAN = '/albedo/work/projects/p_landcoverUNET/unet/runs/historical_selected_icefix_20261209_103534/suite/control/plan.json'
SEED=20261210


def specs(age=1000):
    tuned=read(HERE/'reference/final_reconstruction.json')
    base=dict(encoding='onehot',lr=.003,weight_decay=.0001,focal_gamma=3.,
        modern_band_scale=.35,prev_band_scale=.35,conf_gate=.5,tf_start=.35,tf_end=.08,
        modern_influence=modern_influence(age),lambda_temporal=.18,smoothing=False,differentiable=False,
        temperature=None)
    variants=[]
    for index,name,encoding,swept,smoothing,differentiable in [
                (1,'D_swept_onehot','onehot',True,False,False)]:
        setting=dict(base,encoding=encoding,smoothing=smoothing,differentiable=differentiable)
        if swept:
            for k in ['lr','weight_decay','focal_gamma','modern_band_scale','prev_band_scale','conf_gate']:
                setting[k]=tuned[k]
        if smoothing: setting['temperature']=tuned['temperature']
        if differentiable: setting['lambda_temporal']=tuned['lambda_temporal']
        variants.append(dict(index=index,id=name,settings=setting))
    return variants


def verify_bundle():
    manifest=read(HERE/'manifest.json')
    for rel,expected in manifest['files'].items():
        if sha(HERE/rel)!=expected: raise ValueError(f'Bundle file changed: {rel}')


def load_run(suite):
    verify_bundle()
    suite=Path(suite).resolve(strict=True)
    plan=read(suite/'control/plan.json')
    if sha(suite/'control/plan.json')!=read(suite/'control/plan.sha256.json')['sha256']:
        raise ValueError('Frozen plan changed')
    if sha(HERE/'manifest.json')!=plan['bundle_manifest_sha256']:
        raise ValueError('Runtime bundle differs from prepared bundle')
    for key,receipt in plan['input_receipts'].items():
        p=Path(receipt['path'])
        if p.stat().st_size!=receipt['bytes'] or sha(p)!=receipt['sha256']:
            raise ValueError(f'Registered input changed: {key}: {p}')
    return suite,plan


def prepare(args):
    AGE=args.age
    PREVIOUS_AGE=args.previous_age
    import numpy as np
    import rasterio as rio
    import torch
    from core import compute_tiles
    from ice import mask_path, read_manifest
    from ice_union import build_union
    from utils.dist_matrix2 import load_distance_csv,build_aligned_distance
    verify_bundle()
    labels=args.labels.resolve(strict=True)
    band_csv=args.mapping.resolve(strict=True)
    label_root=args.label_root.resolve(strict=True)
    if not labels.is_relative_to(label_root) or not band_csv.is_relative_to(label_root):
        raise ValueError('Label raster and CSV must be inside the reserved corrected-label directory')
    historical=args.historical_inputs.resolve(strict=True)
    ice_manifest=args.ice_manifest
    if ice_manifest is None:
        source=read(args.ice_source_plan)
        ice_manifest=Path(source['data_root'])/'ice_masks/manifest.json'
    ice_manifest=ice_manifest.resolve(strict=True)
    inputs=dict(labels=str(labels),mapping=str(band_csv),
        environment=str(historical/'paleo/modern/all_ENVI_ALA_masked.tif'),
        modern=str(historical/'paleo/modern/ALA_reclass.tif'),water=str(historical/'paleo/modern/water_mask.tif'),
        previous=str(args.previous.resolve(strict=True)),
        confidence=str(args.confidence.resolve(strict=True)),
        stats=str(historical/'history/climate_stats.npz'),distance=str(historical/'helpers/LC_complete.csv'),
        ice_manifest=str(ice_manifest))
    ice_path,ice_data=mask_path(ice_manifest,AGE,template=inputs['environment'])
    inputs['dynamic_ice']=str(ice_path)
    if sha(inputs['water'])!=ice_data['water_mask_sha256']:
        raise ValueError('Ice cache was prepared with a different water mask')
    original=read(HERE/'reference/historical-input-manifest.json')['files']
    if not args.synthetic:
        for k in ['environment','modern','water','stats','distance']:
            path=Path(inputs[k]); rel=path.relative_to(historical).as_posix()
            if sha(path)!=original[rel]['sha256']: raise ValueError(f'Historical input differs: {k}')
    # Create a new effective mask, never alter the registered dynamic cache.
    staging=tempfile.TemporaryDirectory(prefix='oldnew-ice-union-')
    union_path=Path(staging.name)/f'ice_union_{AGE}.tif'
    union=build_union(ice_path,inputs['modern'],inputs['water'],union_path,
                      age=AGE,kind='modern_map')
    inputs['ice']=str(union_path)
    raw_codes,obs_band=mapping(band_csv)
    classes=[c for c in raw_codes if c!='220']
    if len(classes)<2: raise ValueError('At least two non-ice output classes required')
    windows=[]
    reports={'observed_ice_pixels':0,'raw_ice_votes_on_ice_free_land':0,'eligible_pixels':0}
    input_codes=set(classes)
    if getattr(args,'expected_classes',None):
        if set(classes)!=set(args.expected_classes):raise ValueError('Output class vocabulary changed across chain')
        classes=list(args.expected_classes)
    with rio.open(inputs['environment']) as reference:
        grid=dict(width=reference.width,height=reference.height,crs=str(reference.crs),transform=list(reference.transform))
        if reference.count!=12: raise ValueError('Exactly 12 environmental bands required')
        for k in ['labels','modern','water','previous','confidence','ice']:
            with rio.open(inputs[k]) as src:
                aligned(reference,src)
                if src.count!=(obs_band if k=='labels' else 1): raise ValueError(f'Band count mismatch: {k}')
        bands=[raw_codes.index(c)+1 for c in classes]
        with rio.open(inputs['labels']) as lab,rio.open(inputs['water']) as sea,rio.open(inputs['ice']) as ice:
            for win in compute_tiles(reference.width,reference.height,tile=256,overlap=0):
                land=sea.read(1,window=win)==0
                frozen=ice.read(1,window=win)
                if np.any(land&~np.isin(frozen,[0,1])): raise ValueError('Unknown ice on land')
                votes=lab.read(bands,window=win).astype(np.float32)
                if not np.isfinite(votes).all() or (votes<0).any(): raise ValueError('Invalid votes')
                obs=lab.read(obs_band,window=win)
                observed=obs>0 if args.observation_polarity=='positive' else obs==0
                eligible=observed&land&(frozen==0)&(votes.sum(0)>0)
                reports['eligible_pixels']+=int(eligible.sum())
                reports['observed_ice_pixels']+=int((observed&land&(frozen==1)).sum())
                if '220' in raw_codes:
                    ice_votes=lab.read(raw_codes.index('220')+1,window=win)
                    reports['raw_ice_votes_on_ice_free_land']+=int(((ice_votes>0)&land&(frozen==0)).sum())
                if land.mean()>=.05 and eligible.sum()>=10:
                    windows.append([int(win.col_off),int(win.row_off),int(win.width),int(win.height)])
        with rio.open(inputs['water']) as sea:
            for key in ['modern','previous']:
                with rio.open(inputs[key]) as src:
                    for _,win in src.block_windows(1):
                        land=sea.read(1,window=win)==0
                        values=src.read(1,window=win)
                        valid=land&np.isfinite(values)&(values!=255)&(values!=-1)
                        if src.nodata is not None: valid &= values!=src.nodata
                        found=np.unique(values[valid])
                        if np.any(found!=np.floor(found)) or np.any((found<0)|(found>=255)):
                            raise ValueError('Invalid categorical map codes')
                        input_codes.update(str(int(c)) for c in found)
    if getattr(args,'input_classes',None):
        if input_codes-set(args.input_classes):raise ValueError('Unexpected input code outside frozen chain vocabulary')
        input_codes=set(args.input_classes)
    if len(windows)<10: raise ValueError('Need at least ten eligible tiles for the 90/10 split')
    stats=np.load(inputs['stats'])
    mean,std=stats['mean'],stats['std']
    if mean.shape!=(12,) or std.shape!=(12,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Invalid historical normalization')
    distance=build_aligned_distance(load_distance_csv(inputs['distance']),classes,normalize=True)
    # Missing distances must be resolved rather than silently filled for new classes.
    source_distance=load_distance_csv(inputs['distance'])
    if set(classes)-set(source_distance.index) or set(classes)-set(source_distance.columns):
        raise ValueError('Corrected vocabulary contains classes missing from ecological distance matrix')
    if not np.isfinite(distance.values).all(): raise ValueError('Invalid ecological distance matrix')
    torch.manual_seed(args.seed)
    order=torch.randperm(len(windows)).tolist()
    nval=int(len(windows)*.1)
    train_indices,validation_indices=order[:-nval],order[-nval:]
    receipts={k:dict(path=str(Path(v).resolve()),bytes=Path(v).stat().st_size,sha256=sha(v)) for k,v in inputs.items()}
    plan=dict(version=3,age_bp=AGE,previous_age_bp=PREVIOUS_AGE,seed=args.seed,tile=256,steps=1500,batch_size=8,gaussian_sigma=64.,
        inputs=inputs,input_receipts=receipts,classes=classes,raw_label_classes=raw_codes,
        input_classes=classes+sorted(input_codes-set(classes),key=int),mean=mean.tolist(),std=std.tolist(),
        distance=distance.values.tolist(),grid=grid,windows=windows,train_indices=train_indices,
        validation_indices=validation_indices,statistics_indices=list(range(len(windows))),
        split_policy='seeded legacy random 90/10; exploratory only; separate validation runs required',
        observation_positive=args.observation_polarity=='positive',label_report=reports,
        ice_id=union['union_id'],dynamic_ice_id=ice_data['mask_id'],ice_source_id=ice_data['source_id'],
        ice_union=union,models=specs(AGE),
        inference=[dict(method=m,overlap=o) for m in ['legacy','gaussian'] for o in [64,128]],
        bundle_manifest_sha256=sha(HERE/'manifest.json'),synthetic=bool(args.synthetic),
        source_checkpoint_used=False,fixed_off=['warm_start','HNM','rare_boost','distance_loss','rare_oversample',
            'rare_specialist','rare_centered_windows','F1_confidence','ensemble'],
        budget_policy='fixed 1500 updates; sparse reduction disabled; final-step checkpoint',
        initialization_policy='fresh weights/AdamW; modern anchor at every age')
    suite=args.suite.resolve()
    for v in inputs.values():
        p=Path(v).resolve()
        if p==suite or p.is_relative_to(suite) or suite.is_relative_to(p.parent):
            raise ValueError('Suite must be isolated from inputs')
    suite.mkdir(parents=True,exist_ok=False)
    effective=suite/f'inputs/ice_union_{AGE}.tif'
    effective.parent.mkdir()
    shutil.copyfile(union_path,effective)
    if sha(effective)!=union['sha256']:raise ValueError('Effective ice copy changed')
    inputs['ice']=str(effective)
    receipts['ice']=dict(path=str(effective),bytes=effective.stat().st_size,sha256=sha(effective))
    if getattr(args,'source_suite',None):
        plan['previous_preparation']=dict(suite=str(args.source_suite),
            plan_sha256=sha(args.source_suite/'control/plan.json'))
    shutil.copytree(HERE,suite/'control',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    save(suite/'control/plan.json',plan)
    save(suite/'control/plan.sha256.json',dict(sha256=sha(suite/'control/plan.json')))
    (suite/'logs').mkdir(); (suite/'results').mkdir()
    print(json.dumps(dict(suite=str(suite),age_bp=AGE,previous_age_bp=PREVIOUS_AGE,models=1,maps=4,classes=classes,labels=str(labels),
        previous=inputs['previous'],confidence=inputs['confidence'],report=reports,
        ice_policy=union['provenance']['policy'],ice_counts=union['counts']),indent=2))
    staging.cleanup()


def seed_rng(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)


def state_sha(model):
    import hashlib
    h=hashlib.sha256()
    for k,v in model.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def preflight(args):
    import numpy as np
    import rasterio
    import torch
    suite,plan=load_run(args.suite)
    records=[]
    torch.set_num_threads(8)
    for spec in plan['models']:
        out=suite/'preflight'/spec['id']
        old=load_legacy(plan,spec,out)
        dataset=Tiles(plan,spec,augment=False)
        sample=dataset[plan['train_indices'][0]]
        channels=old.N_INPUT_BANDS_CHAIN
        if sample['x'].shape!=(channels,256,256): raise ValueError('Input channel mismatch')
        if any(not torch.isfinite(v).all() for v in sample.values()): raise ValueError('Nonfinite sample')
        if (sample['mask']*(1-sample['ice_free'])).sum()!=0: raise ValueError('Ice in training mask')
        seed_rng(plan['seed'])
        model=old.UNet(in_ch=channels,classes=len(plan['classes']),base=64)
        # Actual U-Net forward/backward on a small crop verifies channels and loss wiring.
        logits=model(sample['x'][None,:,:32,:32])
        loss=old.PaleoCompositeLoss(lambdas=old.LAMBDAS,gamma=spec['settings']['focal_gamma'])(
            logits,sample['y_soft'][None,:,:32,:32],sample['mask'][None,:32,:32],
            alpha=sample['alpha'][None,:,:32,:32],ice_free=sample['ice_free'][None,:32,:32])
        if not torch.isfinite(loss): raise ValueError('Nonfinite real-source preflight')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError('Nonfinite gradients')
        records.append(dict(id=spec['id'],channels=channels,sample_shape=list(sample['x'].shape),loss=float(loss.detach())))
        del model,logits,loss,dataset,sample
        gc.collect()
    save(suite/'control/runtime-preflight.json',dict(passed=True,plan_sha256=sha(suite/'control/plan.json'),
        source_sha256=sha(HERE/'source/train_timeslices.py'),python=platform.python_version(),torch=torch.__version__,
        numpy=np.__version__,rasterio=rasterio.__version__,checks=records,optimizer_updates=0))
    print(f'Age {plan["age_bp"]} D CPU preflight passed; no optimizer updates; nothing submitted.')


def execute(suite,plan,spec,device,*,test_factory=None,test_steps=None):
    if plan.get('warm_checkpoint') or plan.get('source_checkpoint_used'):
        raise ValueError('Snapshot weights must start fresh')
    if plan['inputs']['previous'] != plan['inputs']['modern'] or plan['previous_age_bp'] != 0:
        raise ValueError('Every snapshot must use the modern anchor')
    if plan['steps'] != 1500:
        raise ValueError('Scientific snapshot budget must be 1500')
    if plan.get('template_only'):raise ValueError('Age templates cannot be trained; bind own-chain feedback first')
    import numpy as np
    import torch
    from inference import infer
    AGE=plan['age_bp']; PREVIOUS_AGE=plan['previous_age_bp']
    root=Path(suite)/'results'/spec['id']
    root.mkdir(exist_ok=True,parents=True)
    # Atomic duplicate protection, retained on failure. Never silently resume.
    with (root/'started.json').open('x') as stream:
        json.dump(dict(plan_sha256=sha(Path(suite)/'control/plan.json'),spec=spec),stream)
    training=root/'training'
    old=load_legacy(plan,spec,training)
    settings=spec['settings']
    seed_rng(plan['seed'])
    if test_factory is not None:
        if not plan['synthetic']: raise ValueError('Test factory forbidden for real runs')
        old.UNet=test_factory
    model_factory=old.UNet
    audit={'updates':0,'successful_weight_loads':0,'weight_decay':settings['weight_decay'],
           'warm_start':bool(plan.get('warm_checkpoint')),'optimizer_policy':'fresh AdamW per age','HNM':False,'rare_conf_boost':1.,'settings':settings}
    original_adam=old.torch.optim.AdamW
    class AuditedAdam(original_adam):
        def __init__(self,*a,**k):
            super().__init__(*a,**k)
            audit['initial_optimizer_state_entries']=len(self.state)
            if self.state:raise ValueError('Optimizer must start fresh at each age')
        def step(self,*a,**k):
            if any(not torch.isfinite(p.grad).all() for g in self.param_groups for p in g['params'] if p.grad is not None):
                raise ValueError('Nonfinite optimizer gradient')
            result=super().step(*a,**k)
            audit['updates']+=1
            audit['actual_lr']=self.param_groups[0]['lr']
            audit['actual_weight_decay']=self.param_groups[0]['weight_decay']
            return result
    def factory(*a,**k):
        model=model_factory(*a,**k)
        audit['seeded_weights_sha256']=state_sha(model)
        if plan.get('warm_checkpoint'):
            warm=plan['warm_checkpoint']
            if sha(warm['path'])!=warm['sha256']:raise ValueError('Warm checkpoint changed')
            payload=torch.load(warm['path'],map_location=device,weights_only=False)
            cfg=payload['config']
            if cfg['timeslice']!=PREVIOUS_AGE or cfg['classes']!=plan['classes'] or cfg['n_input_bands']!=old.N_INPUT_BANDS_CHAIN:
                raise ValueError('Warm checkpoint schema/age mismatch')
            model.load_state_dict(payload['model_state_dict'],strict=True)
            audit['successful_weight_loads']+=1
            audit['warm_checkpoint']=warm
        audit['initial_weights_sha256']=state_sha(model)
        def reject(*a,**k): raise ValueError('Unexpected additional checkpoint load')
        model.load_state_dict=reject
        return model
    old.UNet=factory
    kwargs=dict(max_steps=test_steps or plan['steps'],num_workers=0 if plan['synthetic'] else 2,
        warm_start=False,lr_decay_gamma=1.,base_lr=settings['lr'],focal_gamma=settings['focal_gamma'],
        lambda_temporal=settings['lambda_temporal'],conf_gate=settings['conf_gate'],
        tf_start=settings['tf_start'],tf_end=settings['tf_end'],modern_band_scale=settings['modern_band_scale'],
        prev_band_scale=settings['prev_band_scale'],modern_decay_start_year=14000,
        modern_decay_end_year=60000,modern_influence_min=.1,use_hard_neg_mining=False,
        rare_oversample=False,use_distance_loss=False,use_rare_specialist=False,
        rare_centered_windows=False,use_f1_confidence=False,ensemble_seeds=1,rare_conf_boost=1.)
    kwargs['min_valid_pixels']=0
    audit['sparse_reduction_enabled']=False
    from unittest.mock import patch
    with patch.object(old.torch.optim,'AdamW',AuditedAdam):
        result=old.train_one_slice(AGE,[PREVIOUS_AGE,AGE],old.load_distance_csv(plan['inputs']['distance']),device,**kwargs)
    checkpoint=training/f'unet_LCov{AGE}_chain_final.pt'
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=payload['config']
    if cfg['modern_influence']!=settings['modern_influence']:raise ValueError('Modern influence mismatch')
    if cfg['timeslice']!=AGE:raise ValueError('Checkpoint age mismatch')
    if cfg['classes']!=plan['classes'] or cfg['n_input_bands']!=old.N_INPUT_BANDS_CHAIN:
        raise ValueError('Checkpoint schema mismatch')
    if audit['updates']!=payload['step'] or payload['step']!=cfg['effective_steps']:
        raise ValueError('Optimizer update count mismatch')
    if payload['step'] != (test_steps or 1500):
        raise ValueError('Fixed optimizer update budget not met')
    if audit['successful_weight_loads'] or audit['initial_optimizer_state_entries']:
        raise ValueError('Snapshot did not start fresh')
    if audit['actual_lr']!=settings['lr'] or audit['actual_weight_decay']!=settings['weight_decay']:
        raise ValueError('Optimizer configuration mismatch')
    save(root/'execution-audit.json',audit)
    # Preserve the untouched historical payload; explicit sidecar holds newly recorded settings.
    save(root/'training-result.json',result)
    save(root/'checkpoint-provenance.json',dict(checkpoint_sha256=sha(checkpoint),settings=settings,
        classes=plan['classes'],input_classes=plan['input_classes'],input_receipts=plan['input_receipts'],
        split_sha256=identity([plan['windows'],plan['train_indices'],plan['validation_indices']]),
        initialization=audit,bundle_manifest_sha256=plan['bundle_manifest_sha256']))
    model=model_factory(in_ch=cfg['n_input_bands'],classes=len(plan['classes']),base=64).to(device)
    model.load_state_dict(payload['model_state_dict'],strict=True)
    checkpoint_sha=sha(checkpoint)
    records=[]
    for variant in plan['inference']:
        directory=root/'inference'/f'{variant["method"]}_overlap{variant["overlap"]}'
        record=infer(model,old,plan,spec,directory,variant['method'],variant['overlap'],device)
        record['checkpoint_sha256']=checkpoint_sha
        save(directory/'completed.json',record)
        records.append(record)
        gc.collect()
    save(root/'completed.json',dict(id=spec['id'],checkpoint_sha256=checkpoint_sha,
        checkpoint=str(checkpoint),final_weights_sha256=state_sha(model),maps=records,audit=audit,steps=payload['step']))
    del model,payload
    torch.cuda.empty_cache();gc.collect()
    return read(root/'completed.json')



if __name__=='__main__':
    raise SystemExit('Use snapshots.py; direct fit-engine execution is disabled')
