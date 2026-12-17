"""Age-specific prescribed ICEM masks, aligned exactly to the prediction grid.

Chronology follows PixelFlow's supplied index rule, not guessed NetCDF time units.
Threshold before nearest-neighbour alignment; missing ice on land is an error.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
import rasterio as rio
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import reproject, Resampling
from utils.raster_grid import assert_aligned, grid_differences

SOURCE_NAME = 'TOPicemsk.GLACD26kN9894GE90227A6005GGrBgic.nc'
POLICY = {'version':'external_icem_v1', 'variable':'ICEM', 'age_origin':26100,
          'age_interval':100, 'threshold':0, 'threshold_before_resampling':True,
          'resampling':'nearest', 'ice_class':220, 'unknown':255,
          'ice_confidence':-1.0, 'water_precedence':True}


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def identity(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def layer_index(age):
    age=float(age)
    index=(26100-age)/100
    if not math.isfinite(index) or abs(index-round(index))>1e-8 or not 1<=index<=261:
        raise ValueError('Ice age must be an exact 100-year increment in 0..26000 BP')
    return int(round(index))


def source_crs_and_axis(src):
    """Accept the known 261-layer ICEM chronology; validate CF longitude/latitude."""
    if src.count!=261 or any(src.tags(i).get('NETCDF_VARNAME')!='ICEM' for i in range(1,262)):
        raise ValueError('Expected the 261-layer ICEM variable')
    try:
        axis=np.array([float(src.tags(i)['NETCDF_DIM_T122KP11']) for i in range(1,262)])
    except (ValueError,KeyError) as e:
        raise ValueError('Unrecognized ICEM chronology; refusing to guess layer order') from e
    if not np.allclose(axis,np.linspace(-26,0,261),rtol=0,atol=1e-8):
        raise ValueError('Unexpected ICEM coordinate order')
    tags=src.tags()
    required={'XLONGLOB1#standard_name':'longitude','XLONGLOB1#units':'degrees_east',
              'YLATGLOBP5#standard_name':'latitude','YLATGLOBP5#units':'degrees_north'}
    if any(tags.get(k)!=v for k,v in required.items()):
        raise ValueError('ICEM source lacks the verified longitude/latitude coordinate metadata')
    if src.crs is not None and src.crs!=CRS.from_epsg(4326):
        raise ValueError('Unexpected ICEM CRS')
    # GDAL/rasterio exposes no CRS for this CF file; its explicit lon/lat axes
    # establish the geographic coordinate system used by PixelFlow/terra.
    return CRS.from_epsg(4326)


def binary_and_rotate(values, transform):
    """Preserve unknowns, threshold first, and rotate global 0..360 longitudes."""
    values=np.ma.asarray(values)
    known=~np.ma.getmaskarray(values)&np.isfinite(values.data)
    binary=np.where(known,(values.data>0).astype(np.uint8),255).astype(np.uint8)
    if transform.b!=0 or transform.d!=0 or transform.a<=0 or transform.e>=0:
        raise ValueError('ICEM must use a north-up source grid')
    if transform.c+binary.shape[1]*transform.a>180+1e-8:
        if not np.isclose(transform.c,0) or not np.isclose(binary.shape[1]*transform.a,360):
            raise ValueError('Unrecognized longitude wrap')
        split=180/transform.a
        if not np.isclose(split,round(split)): raise ValueError('Longitude wrap falls within a source pixel')
        binary=np.roll(binary,-int(round(split)),axis=1)
        transform=Affine(transform.a,0,-180,0,transform.e,transform.f)
    return binary,transform


def grid(src):
    return {'width':src.width,'height':src.height,'transform':list(src.transform),'crs':str(src.crs)}


def inspect_mask(path, sea_tif):
    counts={'ice_land_pixels':0,'ice_free_land_pixels':0,'unknown_land_pixels':0}
    with rio.open(path) as src,rio.open(sea_tif) as sea:
        assert_aligned(sea,src)
        for _,win in src.block_windows(1):
            values=src.read(1,window=win); land=sea.read(1,window=win)==0
            if not np.isin(values,[0,1,255]).all(): raise ValueError('Ice mask is not binary/NoData')
            counts['ice_land_pixels']+=int(((values==1)&land).sum())
            counts['ice_free_land_pixels']+=int(((values==0)&land).sum())
            counts['unknown_land_pixels']+=int(((values==255)&land).sum())
    if counts['unknown_land_pixels']:
        raise ValueError(f"Unknown ice status on {counts['unknown_land_pixels']} land pixels")
    return counts


def read_manifest(path):
    path=Path(path); data=json.loads(path.read_text(encoding='utf-8'))
    payload={k:v for k,v in data.items() if k!='mask_id'}
    if data.get('mask_id')!=identity(payload) or data.get('policy')!=POLICY:
        raise ValueError('Ice manifest identity or policy differs')
    return data


def mask_path(manifest_path, year, *, template=None):
    manifest_path=Path(manifest_path); data=read_manifest(manifest_path)
    entry=data['masks'].get(str(int(year)))
    if entry is None or entry['source_index']!=layer_index(year):
        raise ValueError(f'Missing or wrong ice layer for year {year}; prepare it first')
    path=(manifest_path.parent/entry['file']).resolve()
    if manifest_path.parent.resolve() not in path.parents: raise ValueError('Ice path escapes cache')
    if not path.is_file() or file_hash(path)!=entry['sha256']:
        raise ValueError('Ice mask changed or is missing; rebuild preparation')
    with rio.open(path) as src:
        if src.count!=1 or src.dtypes[0]!='uint8' or src.nodata!=255:
            raise ValueError('Invalid cached ice raster schema')
        if grid_differences(data['grid'],src): raise ValueError('Ice cache grid differs from manifest')
        if template is not None:
            with rio.open(template) as ref: assert_aligned(ref,src)
    return path,data


def prepare_masks(source, template, sea_tif, years, directory):
    source=Path(source).resolve(); directory=Path(directory)
    if not source.is_file(): raise FileNotFoundError(f'External ICEM NetCDF required: {source}')
    years=[int(y) for y in years]
    for y in years: layer_index(y)
    with rio.open(template) as ref,rio.open(sea_tif) as sea:
        assert_aligned(ref,sea); target=grid(ref)
    base={'policy':POLICY,'source_sha256':file_hash(source),'source_name':source.name,
          'grid':target,'water_mask_sha256':file_hash(sea_tif)}
    source_id=identity(base); manifest=directory/'manifest.json'
    if manifest.exists():
        previous=read_manifest(manifest)
        if previous['source_id']!=source_id:
            raise ValueError('Ice source/grid/water changed; choose a fresh ice cache directory')
        if all(str(y) in previous['masks'] for y in years):
            for y in years: mask_path(manifest,y,template=template)
            return previous
        raise ValueError('Additional years require a fresh prepared dataset/cache')
    directory.mkdir(parents=True,exist_ok=True)
    entries={}
    with rio.open(f'NETCDF:"{source}":ICEM') as src:
        crs=source_crs_and_axis(src)
        for year in years:
            index=layer_index(year)
            values,transform=binary_and_rotate(src.read(index,masked=True),src.transform)
            path=directory/f'ice_{year}.tif'; temporary=directory/f'.ice_{year}_{uuid.uuid4().hex}.tif'
            profile=dict(driver='GTiff',width=target['width'],height=target['height'],count=1,
                dtype='uint8',crs=target['crs'],transform=Affine(*target['transform'][:6]),
                nodata=255,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
            try:
                with rio.open(temporary,'w',**profile) as dst:
                    reproject(values,rio.band(dst,1),src_transform=transform,src_crs=crs,
                        src_nodata=255,dst_transform=dst.transform,dst_crs=dst.crs,dst_nodata=255,
                        resampling=Resampling.nearest,num_threads=2)
                    dst.update_tags(age_bp=str(year),ICEM_index=str(index),source_id=source_id,
                        ice_rule='ICEM > 0 before nearest-neighbour alignment')
                counts=inspect_mask(temporary,sea_tif)
                os.replace(temporary,path)
            finally:
                if temporary.exists(): temporary.unlink()
            entries[str(year)]={'file':path.name,'source_index':index,'sha256':file_hash(path),**counts}
            print(f'Ice mask {year}: ICEM_{index}, {counts}',flush=True)
    data={**base,'source_id':source_id,'masks':entries}; data['mask_id']=identity(data)
    write_json(manifest,data)
    return data


def compare_observer_labels(label_tif, mapping, ice_tif, sea_tif):
    from utils.dist_matrix import load_band_mapping
    codes=load_band_mapping(str(mapping))
    if '220' not in codes: raise ValueError('Raw observer mapping lacks ice class 220')
    result={'labelled_land_pixels':0,'ice_label_pixels':0,'mismatches':0}
    with rio.open(label_tif) as labels,rio.open(ice_tif) as ice,rio.open(sea_tif) as sea:
        assert_aligned(labels,ice); assert_aligned(labels,sea)
        for _,win in labels.block_windows(1):
            valid=(labels.read(len(codes)+1,window=win)==1)&(sea.read(1,window=win)==0)
            values=ice.read(1,window=win)
            if np.any(valid & ~np.isin(values,[0,1])): raise ValueError('Unknown ice at observed land pixels')
            observed=labels.read(codes.index('220')+1,window=win)>0
            result['labelled_land_pixels']+=int(valid.sum())
            result['ice_label_pixels']+=int((observed&valid).sum())
            result['mismatches']+=int(((observed!=(values==1))&valid).sum())
    if result['mismatches']:
        raise ValueError(f'Observer ice disagrees with external mask: {result}')
    return result


def load_inference_ice(year, template, sea_tif, data_root=None):
    if data_root is None:
        from config.paths2 import DATA_ROOT
        data_root=DATA_ROOT
    root=Path(data_root); manifest=root/'ice_masks/manifest.json'
    if not manifest.exists():
        if (root/'label_policy.json').exists():
            raise ValueError('Prepared vegetation dataset requires external ice masks; rerun preparation')
        return None,None # legacy/synthetic datasets without the new label policy
    path,data=mask_path(manifest,year,template=template)
    policy_path=root/'label_policy.json'
    if policy_path.exists():
        policy=json.loads(policy_path.read_text(encoding='utf-8'))
        if policy.get('external_ice_id')!=data['mask_id']:
            raise ValueError('Labels were not checked against these external ice masks')
    if file_hash(sea_tif)!=data['water_mask_sha256']: raise ValueError('Water mask differs from ice preparation')
    with rio.open(path) as src,rio.open(sea_tif) as sea:
        assert_aligned(src,sea)
        values=src.read(1); land=sea.read(1)==0
    if np.any(land&~np.isin(values,[0,1])): raise ValueError('Unknown ice status on land')
    return (values==1)&land,{'ice_mask_id':data['mask_id'],'ice_source_id':data['source_id'],
        'ice_mask_sha256':data['masks'][str(int(year))]['sha256'],'ice_year_bp':str(int(year)),
        'ice_layer_index':str(layer_index(year)),'ice_class':'220','ice_confidence':'NoData (-1)'}


def verify_prediction(pred_tif, confidence_tif, ice_tif, sea_tif):
    counts={'ice_land_pixels':0,'water_pixels':0,'vegetation_land_pixels':0}
    with rio.open(pred_tif) as pred,rio.open(confidence_tif) as conf,rio.open(ice_tif) as ice,rio.open(sea_tif) as sea:
        for src in (conf,ice,sea): assert_aligned(pred,src)
        for _,win in ice.block_windows(1):
            p=pred.read(1,window=win); c=conf.read(1,window=win); v=ice.read(1,window=win)
            land=sea.read(1,window=win)==0; frozen=land&(v==1); vegetation=land&(v==0)
            if np.any(land&~np.isin(v,[0,1])): raise ValueError('Unknown ice status on land')
            if np.any(frozen&((p!=220)|(c!=-1))): raise ValueError('Ice prediction/confidence overlay failed')
            if np.any(~land&((p!=255)|(c!=-1))): raise ValueError('Water/NoData output changed')
            if np.any(vegetation&((p==220)|(p==255)|~np.isfinite(c)|(c<0)|(c>1))):
                raise ValueError('Invalid vegetation output on ice-free land')
            counts['ice_land_pixels']+=int(frozen.sum()); counts['water_pixels']+=int((~land).sum())
            counts['vegetation_land_pixels']+=int(vegetation.sum())
    return counts


def validate_fold_ice(manifest, paths, years):
    """Bind new vegetation folds to the prepared masks before training starts."""
    rules=manifest.get('cv_rules',{})
    if not rules.get('external_ice_required'):
        if rules.get('policy')=='fixed_spatial_cv_v1':
            raise ValueError('Fixed spatial vegetation folds require external ice verification; rerun preparation')
        return None
    if '220' in [str(c) for c in manifest['classes']]:
        raise ValueError('Prescribed ice cannot also be a learned vegetation output')
    root=Path(paths.DATA_ROOT); metadata=root/'ice_masks/manifest.json'
    data=read_manifest(metadata)
    if data['mask_id']!=manifest.get('external_ice_id'):
        raise ValueError('Fold and external ice identities differ; rebuild preparation')
    policy=json.loads((root/'label_policy.json').read_text(encoding='utf-8'))
    if policy.get('external_ice_id')!=data['mask_id']:
        raise ValueError('Labels were not checked against these external ice masks')
    if file_hash(paths.SEA_MASK_TIF)!=data['water_mask_sha256']:
        raise ValueError('Water mask differs from ice preparation')
    for year in years: mask_path(metadata,year,template=paths.INPUT_TIF)
    return data
