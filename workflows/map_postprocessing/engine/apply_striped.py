"""Apply a sealed water/ice plan using bounded full-width raster stripes.

Same frozen classification function and expected per-map counts as the audited
planner. Only read/write window size changes. Every output pixel is reopened
and checked before publication; execution adapter hash is recorded separately.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'.analysis-packages'),str(ROOT/'.water-postprocess-runtime')]
os.environ['PROJ_DATA']=str(ROOT/'.analysis-packages/rasterio/proj_data')
os.environ['GDAL_PAM_ENABLED']='NO'
import numpy as np
import rasterio as rio
from rasterio.windows import Window
import water_postprocess as w


def windows(source):
    for row in range(0,source.height,512):
        yield Window(0,row,source.width,min(512,source.height-row))


def block(array,window):
    row=int(window.row_off);col=int(window.col_off)
    return array[row:row+int(window.height),col:col+int(window.width)]


def apply(path):
    path=Path(path).resolve(strict=True);record=w.read(path)
    if w.sha(path)!=w.read(path.with_name('water_plan.sha256.json'))['sha256']:
        raise ValueError('Plan changed')
    if record['policy']!=w.POLICY or record['script_sha256']!=w.sha(w.SCRIPT):
        raise ValueError('Frozen classification policy/planner changed')
    if record['label_policy_sha256']!=w.sha(w.SCRIPT.with_name('label_ice_policy.py')):
        raise ValueError('Label ice code changed')
    output=Path(record['output_root']).resolve(strict=True)
    if path.parent!=output:raise ValueError('Plan moved outside prepared directory')
    for key in ['land_zip','water_mask','input_manifest','land_domain']:w.check(record[key])
    for age in record['label_sources'].values():
        for key in ['labels','mapping','mask']:w.check(age[key])
    for item in record['predictions']:
        w.check(item['source']);target=w.output_path(output,item['output'])
        if target.exists() or target.with_suffix('.tif.partial').exists():raise FileExistsError(target)
    execution=dict(adapter='full-width 512-row windows; original per-pixel policy unchanged',
        adapter_sha256=w.sha(Path(__file__)),plan_sha256=w.sha(path),
        started_utc=datetime.now(timezone.utc).isoformat())
    with (output/'apply-started.json').open('x',encoding='utf-8') as stream:json.dump(execution,stream,indent=2)
    records=[]
    with rio.open(record['water_mask']['path']) as water,rio.open(record['land_domain']['path']) as domain:
        # Cache small categorical arrays in RAM. The original float32 water
        # source is row-striped/LZW; repeatedly decoding it dominates runtime.
        raw_water=water.read(1)
        if not np.isin(raw_water,[0,1]).all():raise ValueError('Water source is not binary')
        water_array=raw_water.astype('uint8');del raw_water
        domain_array=domain.read(1)
        water_array.flags.writeable=False;domain_array.flags.writeable=False
        for item in record['predictions']:
            target=w.output_path(output,item['output']);target.parent.mkdir(exist_ok=True)
            temporary=target.with_suffix('.tif.partial');label_record=record['label_sources'][item['label_ice_age']]
            with rio.open(item['source']['path']) as src,rio.open(label_record['mask']['path']) as label_ice:
                w.aligned(src,water);w.aligned(src,domain);w.aligned(src,label_ice)
                original=src.read(1);ice_array=label_ice.read(1)
                original.flags.writeable=False;ice_array.flags.writeable=False
                profile=src.profile.copy();profile.update(num_threads=4)
                with rio.open(temporary,'w',**profile) as dst:
                    counts={}
                    for win in windows(src):
                        corrected,row=w.correct_block(block(original,win),block(water_array,win),
                            block(domain_array,win),block(ice_array,win))
                        dst.write(corrected,1,window=win)
                        for key,value in row.items():counts[key]=counts.get(key,0)+value
                    dst.update_tags(**src.tags())
                    dst.update_tags(postprocess_policy=w.POLICY['id'],natural_earth_zip_sha256=record['land_zip']['sha256'],
                        source_prediction_sha256=item['source']['sha256'],water_mask_sha256=record['water_mask']['sha256'],
                        land_domain_sha256=record['land_domain']['sha256'],imposed_freshwater_code='210',ocean_code='255',ice_code='220',
                        label_ice_sha256=label_record['mask']['sha256'],corrected_labels_sha256=label_record['labels']['sha256'],
                        label_assisted_ice='true',product_role='label-assisted postprocessed copy; not chain feedback or independent evaluation; no corresponding adjusted confidence',
                        execution_adapter_sha256=execution['adapter_sha256'])
                    try:palette=src.colormap(1)
                    except ValueError:palette=None
                    if palette:dst.write_colormap(1,palette)
            if counts!=item['audit']:raise ValueError('Striped application counts differ from original audit')
            with rio.open(temporary) as dst,rio.open(item['source']['path']) as src,rio.open(label_record['mask']['path']) as label_ice:
                w.aligned(src,dst)
                if dst.count!=1 or dst.dtypes[0]!='uint8' or dst.nodata!=255:raise ValueError('Output schema differs')
                for win in windows(src):
                    expected,_=w.correct_block(block(original,win),block(water_array,win),
                        block(domain_array,win),block(ice_array,win))
                    if not np.array_equal(expected,dst.read(1,window=win)):raise ValueError('Output pixel verification failed')
            w.check(item['source']);temporary.replace(target)
            records.append(dict(file=target.relative_to(output).as_posix(),setup=item['setup'],age_bp=item['age_bp'],
                source=item['source'],product=w.receipt(target),audit=counts))
            print(f'Wrote and verified {len(records)}/{len(record["predictions"])}: {target.name}',flush=True)
    w.save(output/'water_completed.json',dict(policy=w.POLICY,plan_sha256=w.sha(path),files=records,
        originals_modified=False,execution=execution))
    return records


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    apply(parser.parse_args().plan)
