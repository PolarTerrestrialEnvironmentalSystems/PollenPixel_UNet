"""Prepare and execute independent warm-start B/D chains; never submit jobs here."""
import argparse
import json
import shutil
import traceback
from pathlib import Path
from types import SimpleNamespace

from core import HERE, aligned, mapping, read, save, sha
from policy import AGES, MODELS, FEEDBACK, modern_influence
import experiment as engine


def receipt(path):
    path=Path(path).resolve(strict=True)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))


def check_receipt(item):
    path=Path(item['path'])
    if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
        raise ValueError(f'Input or receipt changed: {path}')
    return path


def load_chain(suite):
    engine.verify_bundle()
    suite=Path(suite).resolve(strict=True)
    path=suite/'control/chain.json'
    chain=read(path)
    if sha(path)!=read(suite/'control/chain.sha256.json')['sha256']:
        raise ValueError('Frozen chain plan changed')
    if chain['bundle_manifest_sha256']!=sha(HERE/'manifest.json'):
        raise ValueError('Chain code differs from frozen bundle')
    if not chain['synthetic'] and chain['ages']!=AGES:raise ValueError('Scientific age sequence differs')
    if chain['models']!=MODELS or chain['feedback']!=FEEDBACK:raise ValueError('Chain design differs')
    return suite,chain


def inventory(args,ages):
    """Inspect every age's schema, grids and cached mask before writing a suite."""
    import numpy as np
    import rasterio as rio
    from ice import mask_path,read_manifest,SOURCE_NAME
    historical=args.historical_inputs.resolve(strict=True)
    env=historical/'paleo/modern/all_ENVI_ALA_masked.tif'
    modern=historical/'paleo/modern/ALA_reclass.tif'
    water=historical/'paleo/modern/water_mask.tif'
    manifest=args.ice_manifest
    if manifest is None:
        manifest=Path(read(args.ice_source_plan)['data_root'])/'ice_masks/manifest.json'
    manifest=manifest.resolve(strict=True)
    ice=read_manifest(manifest)
    if ice['source_name']!=SOURCE_NAME:raise ValueError('Unexpected ICEM source')
    if sha(water)!=ice['water_mask_sha256']:raise ValueError('Ice water-mask identity mismatch')
    rows=[];classes=None
    with rio.open(env) as ref,rio.open(modern) as mod,rio.open(water) as sea:
        aligned(ref,mod);aligned(ref,sea)
        if ref.count!=12 or mod.count!=1 or sea.count!=1:raise ValueError('Common band count mismatch')
        extra={'220'}
        for _,window in mod.block_windows(1):
            a=mod.read(1,window=window);land=sea.read(1,window=window)==0
            valid=land&np.isfinite(a)&(a!=255)&(a!=-1)
            if mod.nodata is not None:valid &= a!=mod.nodata
            values=np.unique(a[valid])
            if np.any(values!=np.floor(values)) or np.any((values<0)|(values>=255)):
                raise ValueError('Invalid modern category')
            extra.update(str(int(c)) for c in values)
        for age in ages:
            folder=args.label_root/f'LCov_{age}'
            labels=folder/'vote_counts_new.tif';csv=folder/'band_classes_new.csv'
            codes,obs=mapping(csv)
            output=[c for c in codes if c!='220']
            if classes is None:classes=output
            if set(output)!=set(classes):
                raise ValueError(f'Class vocabulary differs at {age}; resolve policy explicitly before preparation')
            with rio.open(labels) as lab:
                aligned(ref,lab)
                if lab.count!=obs:raise ValueError(f'Label band mismatch at {age}')
            mask,_=mask_path(manifest,age,template=env)
            rows.append(dict(age_bp=age,raw_label_classes=codes,output_classes=classes,
                labels=receipt(labels),mapping=receipt(csv),dynamic_ice=receipt(mask)))
    return dict(ages=rows,classes=classes,input_classes=classes+sorted(extra-set(classes),key=int),
                ice_manifest=str(manifest),ice_manifest_receipt=receipt(manifest))


def anchor_confidence(modern,water,target):
    """A deterministic input confidence, not a learned scientific prediction."""
    import numpy as np
    import rasterio as rio
    with rio.open(modern) as src,rio.open(water) as sea:
        profile=src.profile.copy();profile.update(count=1,dtype='float32',nodata=-1,compress='deflate')
        with rio.open(target,'w',**profile) as dst:
            for _,win in src.block_windows(1):
                a=src.read(1,window=win)
                valid=(sea.read(1,window=win)==0)&np.isfinite(a)&(a!=255)&(a!=220)&(a!=-1)
                if src.nodata is not None:valid &= a!=src.nodata
                dst.write(np.where(valid,1.,-1.).astype('float32'),1,window=win)
            dst.update_tags(policy='modern ALA anchor: confidence 1 on valid ice-free land, otherwise -1; not model confidence')


def prepare(args):
    engine.verify_bundle()
    ages=list(getattr(args,'test_ages',AGES))
    if not args.synthetic and ages!=AGES:raise ValueError('Test ages forbidden for real runs')
    inv=inventory(args,ages)
    suite=args.suite.resolve()
    # Never nest suite inside input trees or place inputs inside the suite.
    for root in [args.label_root,args.historical_inputs,Path(inv['ice_manifest']).parent]:
        root=root.resolve()
        if suite==root or suite.is_relative_to(root) or root.is_relative_to(suite):
            raise ValueError('Suite must be isolated from source trees')
    suite.mkdir(parents=True,exist_ok=False)
    shutil.copytree(HERE,suite/'control',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (suite/'inputs').mkdir();(suite/'ages').mkdir();(suite/'chains').mkdir();(suite/'logs').mkdir()
    modern=args.historical_inputs.resolve()/'paleo/modern/ALA_reclass.tif'
    confidence=suite/'inputs/modern_anchor_confidence.tif'
    anchor_confidence(modern,args.historical_inputs/'paleo/modern/water_mask.tif',confidence)
    templates={}
    for i,age in enumerate(ages):
        target=suite/'ages'/str(age)
        options=SimpleNamespace(age=age,previous_age=0 if i==0 else ages[i-1],suite=target,
            labels=args.label_root/f'LCov_{age}/vote_counts_new.tif',
            mapping=args.label_root/f'LCov_{age}/band_classes_new.csv',label_root=args.label_root,
            historical_inputs=args.historical_inputs,previous=modern,confidence=confidence,
            ice_manifest=Path(inv['ice_manifest']),ice_source_plan=None,observation_polarity='positive',
            seed=engine.SEED,synthetic=args.synthetic,expected_classes=inv['classes'],input_classes=inv['input_classes'])
        engine.prepare(options)
        # A template freezes supervision and split; its anchor is a placeholder for later ages.
        plan=read(target/'control/plan.json');plan['template_only']=True
        source=inv['ages'][i]
        for key in ['labels','mapping','dynamic_ice']:
            if plan['input_receipts'][key]!=source[key]:raise ValueError('Source changed during chain preparation')
        save(target/'control/plan.json',plan)
        save(target/'control/plan.sha256.json',dict(sha256=sha(target/'control/plan.json')))
        templates[str(age)]=receipt(target/'control/plan.json')
    chain=dict(version=1,ages=ages,models=MODELS,feedback=FEEDBACK,inventory=inv,templates=templates,
        initialization='modern ALA map, fresh weights at first age; own preceding final-step weights thereafter',
        optimizer='fresh AdamW per age; no optimizer state transfer',
        vocabulary_policy='same output code set required at every age; align CSV bands by class code; freeze input schema',
        anchor=dict(prediction=receipt(modern),confidence=receipt(confidence),reference_age_bp=0),
        bundle_manifest_sha256=sha(HERE/'manifest.json'),synthetic=bool(args.synthetic),
        resources=dict(jobs=len(ages)*2,gpus_per_job=1,cpus=8,mem_gb=64,hours_per_job=12,
            maximum_concurrent_gpus=2,max_gpu_hours=len(ages)*2*12),
        diagnostics=[dict(method=m,overlap=o) for m in ['legacy','gaussian'] for o in [64,128]])
    save(suite/'control/chain.json',chain)
    save(suite/'control/chain.sha256.json',dict(sha256=sha(suite/'control/chain.json')))
    print(json.dumps(dict(prepared=str(suite),fits=len(ages)*2,submitted=False),indent=2))
    return suite,chain


def verify(suite,require_preflight=False):
    suite,chain=load_chain(suite)
    check_receipt(chain['inventory']['ice_manifest_receipt'])
    for item in chain['anchor'].values():
        if isinstance(item,dict):check_receipt(item)
    for age in chain['ages']:
        target=check_receipt(chain['templates'][str(age)]).parent.parent
        _,plan=engine.load_run(target)
        if not plan['template_only']:raise ValueError('Invalid age template')
        if require_preflight:
            pre=read(target/'control/runtime-preflight.json')
            if not pre['passed'] or pre['plan_sha256']!=sha(target/'control/plan.json'):
                raise ValueError('Age template preflight missing or changed')
    return suite,chain


def preflight(args):
    suite,chain=verify(args.suite)
    for age in chain['ages']:
        engine.preflight(SimpleNamespace(suite=suite/'ages'/str(age)))
    save(suite/'control/chain-preflight.json',dict(passed=True,chain_sha256=sha(suite/'control/chain.json'),
        ages=chain['ages'],optimizer_updates=0))


def predecessor(suite,chain,model,index):
    """Reject wrong-chain, wrong-age, changed, partial or noncanonical feedback."""
    if index==0:
        return chain['anchor']['prediction'],chain['anchor']['confidence'],None,None
    age=chain['ages'][index-1]
    runtime=suite/'chains'/model/str(age)
    _,plan=engine.load_run(runtime)
    chain_done=read(runtime/'chain-completed.json')
    if chain_done['plan_sha256']!=sha(runtime/'control/plan.json'):
        raise ValueError('Predecessor chain completion does not match its plan')
    check_receipt(chain_done['result'])
    binding=plan['chain_binding']
    if binding!=dict(model=model,age_bp=age,chain_sha256=sha(suite/'control/chain.json')):
        raise ValueError('Predecessor belongs to another chain')
    if [s['id'] for s in plan['models']]!=[model]:raise ValueError('Predecessor model mismatch')
    path=runtime/'results'/model/'completed.json'
    if Path(chain_done['result']['path']).resolve()!=path.resolve():raise ValueError('Wrong completion path')
    done=read(path)
    if done['id']!=model:raise ValueError('Completion model mismatch')
    maps=[r for r in done['maps'] if r['method']==FEEDBACK['method'] and r['overlap']==FEEDBACK['overlap']]
    if len(maps)!=1:raise ValueError('Canonical feedback missing or ambiguous')
    result=maps[0]
    if result['model_id']!=model or result['age_bp']!=age:raise ValueError('Feedback identity mismatch')
    directory=runtime/'results'/model/'inference/gaussian_overlap128'
    saved=read(directory/'completed.json')
    if saved!=result:raise ValueError('Inference completion differs from model completion')
    outputs=[]
    for kind in ['predicted','confidence']:
        item=result['products'][kind]
        expected=directory/f'landcover_LCov{age}_{kind}.tif'
        if Path(item['file']).resolve()!=expected.resolve():raise ValueError('Feedback path escaped own chain')
        rec=dict(path=str(expected),bytes=item['bytes'],sha256=item['sha256'])
        check_receipt(rec);outputs.append(rec)
    checkpoint=runtime/'results'/model/'training'/f'unet_LCov{age}_chain_final.pt'
    if Path(done['checkpoint']).resolve()!=checkpoint.resolve():raise ValueError('Checkpoint path escaped own chain')
    warm=receipt(checkpoint)
    if warm['sha256']!=done['checkpoint_sha256'] or result['checkpoint_sha256']!=warm['sha256']:
        raise ValueError('Final checkpoint and map identities differ')
    provenance=read(runtime/'results'/model/'checkpoint-provenance.json')
    if provenance['input_classes']!=chain['inventory']['input_classes'] or provenance['classes']!=chain['inventory']['classes']:
        raise ValueError('Warm checkpoint class-code schema differs')
    return *outputs,warm,dict(completion=receipt(path),final_weights_sha256=done['final_weights_sha256'])


def run_age(suite,model,age,device,*,test_factory=None,test_steps=None):
    suite,chain=load_chain(suite)
    if model not in chain['models'] or age not in chain['ages']:raise ValueError('Unknown chain/age')
    if test_factory and not chain['synthetic']:raise ValueError('Test model forbidden for real runs')
    index=chain['ages'].index(age)
    check_receipt(chain['templates'][str(age)])
    template=suite/'ages'/str(age)
    _,base=engine.load_run(template)
    pre=read(template/'control/runtime-preflight.json')
    if not pre['passed'] or pre['plan_sha256']!=sha(template/'control/plan.json'):raise ValueError('Age preflight required')
    previous,confidence,warm,parent=predecessor(suite,chain,model,index)
    check_receipt(previous);check_receipt(confidence)
    runtime=suite/'chains'/model/str(age)
    runtime.mkdir(parents=True,exist_ok=False) # duplicate guard, retained on failure
    shutil.copytree(template/'control',runtime/'control')
    (runtime/'logs').mkdir();(runtime/'results').mkdir()
    base['template_only']=False
    base['models']=[s for s in base['models'] if s['id']==model]
    base['warm_checkpoint']=warm;base['predecessor_completion']=parent
    base['initialization_policy']=chain['initialization']
    base['chain_binding']=dict(model=model,age_bp=age,chain_sha256=sha(suite/'control/chain.json'))
    base['fixed_off']=[x for x in base['fixed_off'] if x!='warm_start']
    base['source_checkpoint_used']=warm is not None
    for key,item in [('previous',previous),('confidence',confidence)]:
        base['inputs'][key]=item['path'];base['input_receipts'][key]=item
    if warm:base['input_receipts']['warm_checkpoint']=warm
    if parent:base['input_receipts']['predecessor_completion']=parent['completion']
    save(runtime/'control/plan.json',base)
    save(runtime/'control/plan.sha256.json',dict(sha256=sha(runtime/'control/plan.json')))
    try:
        # Repeat no-update CPU checks against actual feedback, not template anchor inputs.
        engine.preflight(SimpleNamespace(suite=runtime))
        result=engine.execute(runtime,base,base['models'][0],device,test_factory=test_factory,test_steps=test_steps)
        if result['audit']['successful_weight_loads']!=int(warm is not None):raise ValueError('Warm-load count differs')
        if parent and result['audit']['initial_weights_sha256']!=parent['final_weights_sha256']:
            raise ValueError('Warm initial weights differ from preceding final weights')
        save(runtime/'chain-completed.json',dict(model=model,age_bp=age,chain_binding=base['chain_binding'],
            plan_sha256=sha(runtime/'control/plan.json'),result=receipt(runtime/'results'/model/'completed.json')))
        return result
    except BaseException:
        save(runtime/'failed.json',dict(traceback=traceback.format_exc()))
        raise


def worker(args):
    import torch
    suite,chain=load_chain(args.suite)
    if chain['synthetic']:raise ValueError('Synthetic suite cannot run on cluster')
    if not torch.cuda.is_available():raise ValueError('Allocated CUDA GPU required')
    run_age(suite,args.model,args.age,torch.device('cuda'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--label-root',type=Path,default=Path(engine.LABEL_ROOT))
    p.add_argument('--historical-inputs',type=Path,default=Path(engine.HISTORICAL))
    p.add_argument('--ice-manifest',type=Path)
    p.add_argument('--ice-source-plan',type=Path,default=Path(engine.ICE_SOURCE_PLAN))
    p.set_defaults(synthetic=False)
    for name in ['preflight','verify','worker']:
        p=sub.add_parser(name);p.add_argument('--suite',type=Path,required=True)
        if name=='worker':
            p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--age',type=int,choices=AGES,required=True)
    args=parser.parse_args()
    if args.action=='verify':verify(args.suite,require_preflight=True)
    else:globals()[args.action](args)


if __name__=='__main__':main()
