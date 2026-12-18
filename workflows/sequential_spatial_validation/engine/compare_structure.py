"""Optional post-run structural comparison; never train, infer or submit jobs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import rasterio as rio
from core import aligned,read,save,sha


def structure(values,mask,patches=False):
    codes=sorted(int(c) for c in np.unique(values[mask]))
    total=int(mask.sum())
    if not total:raise ValueError('No common ice-free comparison pixels')
    horizontal=mask[:,1:]&mask[:,:-1]
    vertical=mask[1:]&mask[:-1]
    changed_h=horizontal&(values[:,1:]!=values[:,:-1])
    changed_v=vertical&(values[1:]!=values[:-1])
    eligible_edges=int(horizontal.sum()+vertical.sum())
    result=dict(pixels=total,classes={},neighbor_transition_fraction=
                float((changed_h.sum()+changed_v.sum())/max(1,eligible_edges)),local_entropy_bits={})
    # Pixel units on the unchanged native grid; no area-in-km claims for lat/lon.
    for code in codes:
        present=(values==code)&mask
        row=dict(pixels=int(present.sum()),fraction=float(present.sum()/total))
        if patches:
            from scipy.ndimage import label
            components,count=label(present) # 4-neighbour connectivity
            sizes=np.bincount(components.ravel())[1:]
            row.update(patch_count=int(count),mean_patch_pixels=float(sizes.mean()) if count else 0.,
                       median_patch_pixels=float(np.median(sizes)) if count else 0.,
                       largest_patch_pixels=int(sizes.max()) if count else 0)
            del components,sizes
        result['classes'][str(code)]=row
    # Weighted mean local class entropy at three native-grid window widths.
    for scale in [32,128,512]:
        height,width=values.shape
        H,W=(height+scale-1)//scale,(width+scale-1)//scale
        yy=np.arange(height)//scale
        xx=np.arange(width)//scale
        counts=np.zeros((H,W),dtype=np.int64)
        entropy=np.zeros((H,W),dtype=np.float64)
        # Reduce row strips, avoiding a full-raster int64 block-index allocation.
        for row in range(height):
            counts[yy[row]]+=np.bincount(xx[mask[row]],minlength=W)
        for code in codes:
            mass=np.zeros((H,W),dtype=np.int64)
            for row in range(height):
                eligible=mask[row]&(values[row]==code)
                mass[yy[row]]+=np.bincount(xx[eligible],minlength=W)
            probability=mass/np.maximum(counts,1)
            positive=probability>0
            entropy[positive]-=probability[positive]*np.log2(probability[positive])
        result['local_entropy_bits'][str(scale)]=float((entropy*counts).sum()/total)
    return result


def agreement(values,reference,mask):
    codes=sorted(set(np.unique(values[mask]).tolist())|set(np.unique(reference[mask]).tolist()))
    per_class={}
    for code in codes:
        a=(values==code)&mask;b=(reference==code)&mask
        union=int((a|b).sum());intersection=int((a&b).sum())
        per_class[str(int(code))]=dict(iou=intersection/union if union else None,
            reference_pixels=int(b.sum()),predicted_pixels=int(a.sum()))
    return dict(exact_agreement=float((values[mask]==reference[mask]).mean()),
                mean_class_iou=float(np.mean([r['iou'] for r in per_class.values() if r['iou'] is not None])),
                per_class=per_class)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--historical-reference',type=Path)
    p.add_argument('--patches',action='store_true',help='Also compute exact 4-neighbour patch sizes; requires scipy')
    args=p.parse_args()
    plan=read(args.suite/'control/plan.json')
    paths={}
    for model in plan['models']:
        receipt=read(args.suite/'results'/model['id']/'completed.json')
        if len(receipt['maps'])!=4:raise ValueError('Incomplete model')
        for record in receipt['maps']:
            product=record['products']['predicted']
            if sha(product['file'])!=product['sha256']:raise ValueError('Prediction changed')
            paths[f'{model["id"]}/{record["method"]}_overlap{record["overlap"]}']=Path(product['file'])
    baseline='B_legacy_onehot/legacy_overlap64'
    with rio.open(plan['inputs']['water']) as sea,rio.open(plan['inputs']['ice']) as ice:
        aligned(sea,ice)
        common=(sea.read(1)==0)&(ice.read(1)==0)
        for path in list(paths.values())+([args.historical_reference] if args.historical_reference else []):
            with rio.open(path) as src:
                aligned(sea,src)
                values=src.read(1)
                common &= (values!=255)&(values!=220)
                if src.nodata is not None:common &= values!=src.nodata
    if not common.any():raise ValueError('No common comparison support')
    references={baseline:paths[baseline]}
    if args.historical_reference:references['historical_published']=args.historical_reference
    refs={}
    for name,path in references.items():
        with rio.open(path) as src:refs[name]=src.read(1)
    report=dict(comparison_pixels=int(common.sum()),support='same common valid ice-free land across every map',
        validation=False,description='Structural resemblance and reproduction only; ecological validation uses separate runs',
        references={k:dict(path=str(v),sha256=sha(v)) for k,v in references.items()},maps={})
    for name,path in paths.items():
        with rio.open(path) as src:values=src.read(1)
        report['maps'][name]=dict(structure=structure(values,common,args.patches),
                                 agreement={k:agreement(values,v,common) for k,v in refs.items()})
        print(f'Compared {name}',flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'comparison.json',report)
    with (args.output/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['map','agreement_with_B','mean_class_iou_with_B',
                              'neighbor_transition_fraction','entropy_32','entropy_128','entropy_512'])
        writer.writeheader()
        for name,row in report['maps'].items():
            s=row['structure'];a=row['agreement'][baseline]
            writer.writerow(dict(map=name,agreement_with_B=a['exact_agreement'],mean_class_iou_with_B=a['mean_class_iou'],
                neighbor_transition_fraction=s['neighbor_transition_fraction'],
                **{f'entropy_{k}':v for k,v in s['local_entropy_bits'].items()}))


if __name__=='__main__':main()
