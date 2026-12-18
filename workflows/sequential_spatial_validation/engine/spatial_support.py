"""Original spatial layouts and train-only statistics for the unchanged D science."""
import copy
import csv
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio as rio
from rasterio.windows import Window
from core import HERE,aligned,identity,mapping,read,save,sha
from policy import MODELS,FEEDBACK
import fold_geometry as geometry


def select_folds(args,inventory):
    reference=read(HERE/'reference/fold_reference.json')
    candidates=[args.fold_dir] if args.fold_dir else [args.project/p for p in [
        'data_tgs/prepared/selection_source/stage_1b_setup','data_tgs/prepared/stage_1a/folds',
        'data_tgs/prepared/pilot_five_ages']]
    for folder in candidates:
        paths=[folder/f'fold_{i:02d}.json' for i in range(3)]
        if not all(p.is_file() for p in paths):continue
        folds=[read(p) for p in paths]
        if not args.synthetic and geometry.geometry_id(folds[1])!=reference['fold_01_geometry_sha256']:continue
        check_layouts(folds,reference if not args.synthetic else None)
        with rio.open(args.historical_inputs/'paleo/modern/all_ENVI_ALA_masked.tif') as env:
            for fold in folds:
                if (fold['width'],fold['height'],fold['crs'])!=(env.width,env.height,str(env.crs)) or not np.allclose(fold['transform'],list(env.transform),atol=1e-9,rtol=0):
                    raise ValueError('Saved folds do not match historical predictor grid')
        return list(zip(paths,folds))
    raise ValueError('No original three-fold setup matches archived fold_01 geometry; supply --fold-dir with the original saved folds, never regenerate them')


def check_layouts(folds,reference=None):
    universes=[];tests=[];validation=set()
    if len(folds)!=3:raise ValueError('Exactly three folds required')
    for fold in folds:
        geometry.validate_geometry(fold)
        if fold['tile_size']!=256:raise ValueError('Expected 256-pixel spatial tiles')
        if reference and any(fold[k]!=reference[k] for k in ['buffer_pixels','width','height']):
            raise ValueError('Original fold dimensions/buffer differ')
        held={tuple(t['window']) for t in fold['tiles'] if t['split']=='validation'}
        test={tuple(t['window']) for t in fold['tiles'] if t['split']=='test'}
        if not held or not test or validation&held:raise ValueError('Empty/repeated validation or test geography')
        validation|=held;tests.append(test)
        universes.append({tuple(t['window']) for t in fold['tiles']})
    if any(w!=universes[0] for w in universes) or any(t!=tests[0] for t in tests):
        raise ValueError('Folds differ in tile universe or permanent test areas')


def training_normalization(fold,environment,water,target):
    """Original fold policy: finite environmental values on saved training land.

    No label availability, class frequency, test/validation area, or age-specific
    ice is used to select these normalization pixels. Geography is fixed by fold.
    """
    sums=np.zeros(12);squares=np.zeros(12);counts=np.zeros(12,dtype=np.int64)
    with rio.open(environment) as env,rio.open(water) as sea:
        aligned(env,sea)
        for tile in fold['tiles']:
            if tile['split']!='train':continue
            win=Window(*tile['window']);a=env.read(window=win).astype(np.float64)
            valid=np.isfinite(a)&(sea.read(1,window=win)==0)[None]&(a!=214748368)
            if env.nodata is not None:valid &= a!=env.nodata
            safe=np.where(valid,a,0.)
            sums+=safe.sum((1,2));squares+=(safe*safe).sum((1,2));counts+=valid.sum((1,2))
    if (counts==0).any():raise ValueError('Empty training environmental band')
    mean=sums/counts;std=np.sqrt(np.maximum(0,squares/counts-mean**2));std=np.where(std<1e-6,1.,std)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():raise ValueError('Nonfinite training normalization')
    np.savez(target,mean=mean,std=std,counts=counts)
    return dict(mean=mean.tolist(),std=std.tolist(),counts=counts.tolist(),
        policy='finite land pixels in saved training windows only; fixed across ages',
        windows_sha256=identity(sorted(t['window'] for t in fold['tiles'] if t['split']=='train')))


def prepare_templates(args,ages,inv,folds,engine,inventory,anchor_confidence,receipt):
    suite=args.suite.resolve()
    for source in [args.label_root,args.historical_inputs,Path(inv['ice_manifest']).parent]+[p.parent for p,f in folds]:
        source=source.resolve()
        if suite==source or suite.is_relative_to(source) or source.is_relative_to(suite):raise ValueError('Suite must be isolated from inputs and original folds')
    suite.mkdir(parents=True,exist_ok=False)
    shutil.copytree(HERE,suite/'control',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['inputs','ages','common_ages','chains','logs']:(suite/name).mkdir()
    historical=args.historical_inputs.resolve();modern=historical/'paleo/modern/ALA_reclass.tif'
    environment=historical/'paleo/modern/all_ENVI_ALA_masked.tif';water=historical/'paleo/modern/water_mask.tif'
    confidence=suite/'inputs/modern_anchor_confidence.tif';anchor_confidence(modern,water,confidence)
    fold_receipts=[];layouts={};norms={}
    for model,(path,fold) in zip(MODELS,folds):
        original=suite/'control'/f'original_{model}.json';shutil.copyfile(path,original)
        if sha(original)!=sha(path):raise ValueError('Original fold copy changed')
        fold_receipts.append(receipt(original));layouts[model]=dict(path=str(original),source=receipt(path),
            copied=receipt(original),geometry_sha256=geometry.geometry_id(fold))
        target=suite/'inputs'/f'{model}_climate_stats.npz'
        norms[model]=training_normalization(fold,environment,water,target)
        norms[model]['receipt']=receipt(target)
    templates={}
    for index,age in enumerate(ages):
        common=suite/'common_ages'/str(age)
        options=SimpleNamespace(age=age,previous_age=0 if index==0 else ages[index-1],suite=common,
            labels=args.label_root/f'LCov_{age}/vote_counts_new.tif',mapping=args.label_root/f'LCov_{age}/band_classes_new.csv',
            label_root=args.label_root,historical_inputs=args.historical_inputs,previous=modern,confidence=confidence,
            ice_manifest=Path(inv['ice_manifest']),ice_source_plan=None,observation_polarity='positive',seed=engine.SEED,
            synthetic=args.synthetic,expected_classes=inv['classes'],input_classes=inv['input_classes'])
        engine.prepare(options);base=read(common/'control/plan.json');base['template_only']=True
        for key in ['labels','mapping','dynamic_ice']:
            if base['input_receipts'][key]!=inv['ages'][index][key]:raise ValueError('Source changed during preparation')
        save(common/'control/plan.json',base);save(common/'control/plan.sha256.json',dict(sha256=sha(common/'control/plan.json')))
        for model,(_,fold) in zip(MODELS,folds):
            plan=copy.deepcopy(base);partitions={tuple(t['window']):t['split'] for t in fold['tiles']}
            plan['models']=[s for s in plan['models'] if s['id']==model]
            plan['train_indices']=[i for i,w in enumerate(plan['windows']) if partitions.get(tuple(w))=='train']
            plan['validation_indices']=[i for i,w in enumerate(plan['windows']) if partitions.get(tuple(w))=='validation']
            plan['statistics_indices']=list(plan['train_indices'])
            if not plan['train_indices']:raise ValueError(f'No eligible training supervision in {model} at {age}')
            plan['spatial_fold']=layouts[model];plan['normalization']=norms[model]
            plan['mean']=norms[model]['mean'];plan['std']=norms[model]['std']
            plan['inputs']['stats']=norms[model]['receipt']['path'];plan['input_receipts']['stats']=norms[model]['receipt']
            plan['input_receipts']['spatial_fold']=layouts[model]['copied']
            plan['split_policy']='original fixed spatial fold; validation, test, buffers, unassigned areas excluded from training and class statistics'
            # The reference's legacy class list is geometry metadata, not D's output policy.
            plan['evaluation_policy']='Gaussian128 against unsmoothed nonice raw-vote argmax; ties resolve by frozen class order; all D output classes retained'
            validate_plan(plan)
            target=suite/'ages'/model/str(age);target.mkdir(parents=True)
            shutil.copytree(common/'control',target/'control');(target/'results').mkdir();(target/'logs').mkdir()
            save(target/'control/plan.json',plan);save(target/'control/plan.sha256.json',dict(sha256=sha(target/'control/plan.json')))
            templates[f'{model}/{age}']=receipt(target/'control/plan.json')
    chain=dict(version=1,ages=ages,models=MODELS,model_version='D_swept_onehot',feedback=FEEDBACK,
        inventory=inv,templates=templates,fold_receipts=fold_receipts,layouts=layouts,normalization=norms,
        initialization='modern ALA anchor, fresh first-age weights, strict own-fold warm final-step weights thereafter',
        optimizer='fresh AdamW per age',anchor=dict(prediction=receipt(modern),confidence=receipt(confidence),reference_age_bp=0),
        bundle_manifest_sha256=sha(HERE/'manifest.json'),synthetic=bool(args.synthetic),
        resources=dict(jobs=len(ages)*3,gpus_per_job=1,cpus=8,mem_gb=64,hours_per_job=12,
            maximum_concurrent_gpus=3,max_gpu_hours=len(ages)*3*12),
        evaluation='own-fold Gaussian128 training/validation/permanent-test metrics; empty support NA; no checkpoint selection',
        diagnostics=[dict(method=m,overlap=o) for m in ['legacy','gaussian'] for o in [64,128]])
    save(suite/'control/chain.json',chain);save(suite/'control/chain.sha256.json',dict(sha256=sha(suite/'control/chain.json')))
    print(json.dumps(dict(prepared=str(suite),folds=3,fits=len(ages)*3,submitted=False),indent=2))
    return suite,chain


def validate_plan(plan):
    fold=read(plan['spatial_fold']['path'])
    if sha(plan['spatial_fold']['path'])!=plan['spatial_fold']['copied']['sha256'] or geometry.geometry_id(fold)!=plan['spatial_fold']['geometry_sha256']:
        raise ValueError('Frozen spatial fold changed')
    geometry.validate_geometry(fold)
    partitions={tuple(t['window']):t['split'] for t in fold['tiles']}
    train=plan['train_indices'];validation=plan['validation_indices']
    if not train or plan['statistics_indices']!=train or set(train)&set(validation):raise ValueError('Invalid training/statistics scope')
    for indices,name in [(train,'train'),(validation,'validation')]:
        if len(indices)!=len(set(indices)) or any(partitions.get(tuple(plan['windows'][i]))!=name for i in indices):
            raise ValueError('Held-out or buffer tile leaked into training/statistics')
    norm=plan['normalization']
    if norm['windows_sha256']!=identity(sorted(t['window'] for t in fold['tiles'] if t['split']=='train')):
        raise ValueError('Normalization uses different geography')
    if plan['mean']!=norm['mean'] or plan['std']!=norm['std'] or plan['input_receipts']['stats']!=norm['receipt']:
        raise ValueError('Normalization differs from frozen train-only statistics')
    if sha(norm['receipt']['path'])!=norm['receipt']['sha256']:raise ValueError('Normalization file changed')


def confusion_metrics(cm,classes,rare):
    rows=cm.sum(1);cols=cm.sum(0);tp=cm.diagonal();n=int(cm.sum())
    f1=np.divide(2*tp,rows+cols,out=np.zeros(len(rows),float),where=(rows+cols)>0)
    recall=np.divide(tp,rows,out=np.zeros(len(rows),float),where=rows>0)
    precision=np.divide(tp,cols,out=np.zeros(len(rows),float),where=cols>0)
    active=(rows+cols)>0;rare=[i for i in rare if rows[i]>0]
    acc=float(tp.sum()/n) if n else None;expected=float(rows.astype(float)@cols/(n*n)) if n else None
    return dict(n_valid=n,accuracy=acc,macro_f1=float(f1[active].mean()) if n else None,
        balanced_accuracy=float(recall[rows>0].mean()) if n else None,
        rare_f1=float(f1[rare].mean()) if rare else None,
        kappa=(acc-expected)/(1-expected) if n and expected<1-1e-12 else None,
        per_class={c:dict(n_true=int(rows[i]),n_pred=int(cols[i]),precision=float(precision[i]),
            recall=float(recall[i]) if rows[i] else None,f1=float(f1[i])) for i,c in enumerate(classes)},
        confusion_matrix=cm.tolist())


def evaluate(runtime,plan,result):
    validate_plan(plan)
    fold=read(plan['spatial_fold']['path']);classes=plan['classes'];k=len(classes)
    raw,obs=mapping(plan['inputs']['mapping']);bands=[raw.index(c)+1 for c in classes]
    record=next(r for r in result['maps'] if (r['method'],r['overlap'])==('gaussian',128))
    path=Path(record['products']['predicted']['file'])
    if sha(path)!=record['products']['predicted']['sha256']:raise ValueError('Evaluation prediction changed')
    stats=read(Path(runtime)/'results'/plan['models'][0]['id']/'training/class-statistics.json')
    if stats['indices']!=plan['train_indices']:raise ValueError('Learned class statistics leaked outside training')
    rare=stats['rare_class_ids'];cm={p:np.zeros((k,k),np.int64) for p in ['train','validation','test']}
    ties={p:0 for p in cm};observer={p:0. for p in cm};support={p:0 for p in cm}
    lut=np.full(256,-1,np.int16)
    for i,c in enumerate(classes):lut[int(c)]=i
    with ExitStack() as stack:
        src={key:stack.enter_context(rio.open(plan['inputs'][key])) for key in ['labels','water','ice']}
        pred=stack.enter_context(rio.open(path))
        for obj in [*src.values(),pred]:aligned(src['labels'],obj)
        for tile in fold['tiles']:
            partition=tile['split']
            if partition not in cm:continue
            win=Window(*tile['window']);votes=src['labels'].read(bands,window=win).astype(np.float64)
            observed=src['labels'].read(obs,window=win)>0
            valid=observed&(src['water'].read(1,window=win)==0)&(src['ice'].read(1,window=win)==0)&(votes.sum(0)>0)
            if not np.isfinite(votes).all() or (votes<0).any():raise ValueError('Invalid evaluation votes')
            if not valid.any():continue
            values=pred.read(1,window=win);idx=lut[values]
            if np.any(valid&(idx<0)):raise ValueError('Invalid prediction on evaluation support')
            truth=votes.argmax(0)
            cm[partition]+=np.bincount((truth[valid]*k+idx[valid]).ravel(),minlength=k*k).reshape(k,k)
            ties[partition]+=int((valid&((votes==votes.max(0)[None]).sum(0)>1)).sum())
            raw_total=src['labels'].read(list(range(1,len(raw)+1)),window=win).astype(np.float64).sum(0)
            chosen=np.take_along_axis(votes,idx.clip(0)[None],axis=0)[0]
            observer[partition]+=float((chosen[valid]/raw_total[valid]).sum());support[partition]+=int(valid.sum())
    records={}
    for partition,matrix in cm.items():
        records[partition]=confusion_metrics(matrix,classes,rare)
        records[partition].update(tied_majority_pixels=ties[partition],
            raw_observer_agreement=observer[partition]/support[partition] if support[partition] else None,
            note=None if support[partition] else 'No observed ice-free nonice support; metrics NA; chain may continue')
    output=dict(model=plan['models'][0]['id'],version='D_swept_onehot',age_bp=plan['age_bp'],
        inference='gaussian_overlap128',prediction_sha256=record['products']['predicted']['sha256'],
        split_sha256=plan['spatial_fold']['geometry_sha256'],statistics_scope='training only',
        definitions=dict(truth='unsmoothed nonice raw-vote argmax, ties resolve by frozen class order',
            macro_f1='union of classes present in truth or prediction',
            observer_agreement='equal-pixel raw votes for predicted class divided by ALL raw votes',
            support='observed positive mask, ice-free land, positive nonice vote sum; no ecological class exclusions'),
        classes=classes,partitions=records)
    save(Path(runtime)/'evaluation.json',output)
    return output


def summarize(suite):
    suite=Path(suite);chain=read(suite/'control/chain.json');rows=[];per_class=[]
    for model in chain['models']:
        for age in chain['ages']:
            runtime=suite/'chains'/model/str(age);seal=runtime/'chain-completed.json'
            if not seal.exists():continue
            receipt=read(seal)['evaluation'];path=runtime/'evaluation.json'
            if str(path.resolve())!=receipt['path'] or sha(path)!=receipt['sha256']:raise ValueError('Evaluation receipt changed')
            record=read(path)
            for partition,metrics in record['partitions'].items():
                row=dict(model=model,age_bp=age,partition=partition,**{key:metrics[key] for key in [
                    'n_valid','accuracy','macro_f1','balanced_accuracy','rare_f1','kappa','raw_observer_agreement','tied_majority_pixels','note']})
                rows.append(row)
                for code,scores in metrics['per_class'].items():per_class.append(dict(model=model,age_bp=age,partition=partition,class_code=code,**scores))
    for name,data in [('spatial_metrics.csv',rows),('spatial_per_class_metrics.csv',per_class)]:
        if not data:continue
        destination=suite/name;temporary=destination.with_suffix('.csv.partial')
        with temporary.open('x',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader()
            for row in data:writer.writerow({key:'NA' if value is None else value for key,value in row.items()})
        temporary.replace(destination)
    print(json.dumps(dict(completed_fits=len(rows)//3,summary=str(suite/'spatial_metrics.csv')),indent=2))
