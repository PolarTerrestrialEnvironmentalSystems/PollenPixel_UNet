"""Read-only full-grid audit; no training, submission or input mutation."""
import argparse
import json
from pathlib import Path
import numpy as np
import rasterio as rio


def assert_grid(reference, other):
    same_geometry=(reference.width,reference.height,reference.crs)==(other.width,other.height,other.crs)
    differences=np.asarray(tuple(other.transform))-np.asarray(tuple(reference.transform))
    if not same_geometry or not np.allclose(tuple(reference.transform),tuple(other.transform),atol=1e-9,rtol=0):
        raise ValueError(json.dumps({'error':'Grid mismatch','reference':str(reference.name),
            'other':str(other.name),'reference_shape':[reference.height,reference.width],
            'other_shape':[other.height,other.width],'reference_crs':str(reference.crs),
            'other_crs':str(other.crs),'transform_delta':differences.tolist()},indent=2))


def counts(observed,land,ice_votes,nonice_votes,prescribed):
    ice_free=land&~prescribed
    labelled_ice=ice_votes>0
    has_nonice=nonice_votes>0
    disagreement=ice_free&labelled_ice
    return {
        'land_pixels':int(land.sum()),
        'prescribed_ice_land_pixels':int((land&prescribed).sum()),
        'prescribed_ice_water_pixels':int((~land&prescribed).sum()),
        'raw_ice_votes_on_ice_free_land_all':int(disagreement.sum()),
        'raw_ice_votes_on_ice_free_land_observed':int((disagreement&observed).sum()),
        'observed_ice_only_on_prescribed_free':int((disagreement&observed&~has_nonice).sum()),
        'observed_mixed_ice_nonice_on_prescribed_free':int((disagreement&observed&has_nonice).sum()),
        'observed_nonice_votes_on_prescribed_ice':int((land&prescribed&observed&has_nonice).sum()),
        'observed_ice_free_without_nonice_votes':int((ice_free&observed&~has_nonice).sum()),
        'eligible_observed_ice_free_with_nonice_votes':int((ice_free&observed&has_nonice).sum())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True)
    args=parser.parse_args()
    plan=json.loads((args.suite/'control/plan.json').read_text())
    paths=plan['inputs']
    raw=plan['raw_label_classes']
    if '220' not in raw:raise ValueError('Label CSV contains no ice class')
    ice_band=raw.index('220')+1
    nonice=[i+1 for i,c in enumerate(raw) if c!='220']
    totals={}
    with rio.open(paths['labels']) as labels,rio.open(paths['ice']) as ice,rio.open(paths['water']) as sea:
        for src in [ice,sea]:
            assert_grid(labels,src)
        # Native storage blocks partition the grid exactly; no repeated clamped edge windows.
        for _,window in labels.block_windows(1):
            land=sea.read(1,window=window)==0
            frozen=ice.read(1,window=window)
            if np.any(land&~np.isin(frozen,[0,1])):raise ValueError('Unknown ice on land')
            ice_votes=labels.read(ice_band,window=window)
            nonice_votes=labels.read(nonice,window=window).sum(0,dtype=np.float64)
            obs=labels.read(len(raw)+1,window=window)
            observed=obs>0 if plan['observation_positive'] else obs==0
            block=counts(observed,land,ice_votes,nonice_votes,frozen==1)
            for k,v in block.items():totals[k]=totals.get(k,0)+v
    assert totals['raw_ice_votes_on_ice_free_land_observed']==(
        totals['observed_ice_only_on_prescribed_free']+totals['observed_mixed_ice_nonice_on_prescribed_free'])
    print(json.dumps({'suite':str(args.suite),'label_path':paths['labels'],'ice_path':paths['ice'],
        'counts_are_unique_grid_pixels':True,'counts':totals,
        'interpretation':{'ice_only_on_prescribed_free':'No non-ice target; current adapter excludes these observations',
                          'mixed_on_prescribed_free':'Current adapter retains non-ice votes and discards ice votes',
                          'nonice_on_prescribed_ice':'Current adapter excludes all supervision under prescribed ice'}},indent=2))


if __name__=='__main__':main()
