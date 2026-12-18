"""Prescribed ice at any age = that age's dynamic ice OR fixed modern ice."""
from pathlib import Path
import numpy as np
import rasterio as rio
from core import aligned, identity, mapping, sha

POLICY={'version':'dynamic_or_modern_ice_v2_ice_over_water','ice_class':220,'ice_precedence_over_water':True,
        'rule':'dynamic_mask == 1 OR modern_source_is_ice',
        'modern_label_rule':'raw class-220 votes > 0',
        'modern_map_rule':'class code == 220'}


def build_union(dynamic, modern, water, output, *, age, kind, modern_mapping=None):
    """Stream a NEW aligned binary mask. Existing masks and labels remain untouched."""
    if kind not in ['corrected_modern_labels','modern_map']:
        raise ValueError('Explicit modern ice source required')
    modern_band=1
    if kind=='corrected_modern_labels':
        codes,count=mapping(modern_mapping)
        if '220' not in codes:raise ValueError('Modern observer timeslice lacks ice class 220')
        modern_band=codes.index('220')+1
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    counts=dict(land_pixels=0,dynamic_ice_pixels=0,modern_ice_pixels=0,union_ice_pixels=0,
                dynamic_ice_land_pixels=0,modern_ice_land_pixels=0,both_ice_land_pixels=0,
                modern_only_added_pixels=0,modern_only_added_land_pixels=0,
                union_ice_land_pixels=0,union_ice_water_pixels=0)
    with rio.open(dynamic) as dyn,rio.open(modern) as mod,rio.open(water) as sea:
        aligned(dyn,mod);aligned(dyn,sea)
        if dyn.count!=1 or sea.count!=1:raise ValueError('Single-band dynamic/water masks required')
        if kind=='corrected_modern_labels' and mod.count!=count:raise ValueError('Modern label band count differs from mapping')
        if kind=='modern_map' and mod.count!=1:raise ValueError('Modern category map must have one band')
        profile=dict(driver='GTiff',width=dyn.width,height=dyn.height,count=1,dtype='uint8',
            crs=dyn.crs,transform=dyn.transform,nodata=255,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
        with rio.open(output,'w',**profile) as dst:
            for _,win in dst.block_windows(1):
                land=sea.read(1,window=win)==0
                d=dyn.read(1,window=win)
                if np.any(land&~np.isin(d,[0,1])):raise ValueError('Unknown dynamic ice on land')
                values=mod.read(modern_band,window=win)
                known=np.isfinite(values)
                if mod.nodata is not None:known &= values!=mod.nodata
                m=(values>0 if kind=='corrected_modern_labels' else values==220)&known
                d=d==1
                union=d|m
                dst.write(union.astype('uint8'),1,window=win)
                for key,mask in [('land_pixels',land),('dynamic_ice_pixels',d),('modern_ice_pixels',m),
                                 ('union_ice_pixels',union),('dynamic_ice_land_pixels',d&land),
                                 ('modern_ice_land_pixels',m&land),('both_ice_land_pixels',d&m&land),
                                 ('modern_only_added_pixels',m&~d),('modern_only_added_land_pixels',m&~d&land),
                                 ('union_ice_land_pixels',union&land),('union_ice_water_pixels',union&~land)]:
                    counts[key]+=int(mask.sum())
            provenance=dict(policy=POLICY,age_bp=int(age),modern_source_kind=kind,
                dynamic_sha256=sha(dynamic),modern_sha256=sha(modern),water_sha256=sha(water),
                modern_mapping_sha256=sha(modern_mapping) if modern_mapping else None)
            union_id=identity(provenance)
            dst.update_tags(ice_union_id=union_id,age_bp=str(age),ice_policy=POLICY['version'],
                dynamic_mask_sha256=provenance['dynamic_sha256'],modern_ice_source_sha256=provenance['modern_sha256'],
                modern_ice_source_kind=kind,ice_rule=POLICY['rule'])
    return dict(union_id=union_id,provenance=provenance,counts=counts,sha256=sha(output))
