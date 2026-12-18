"""Compare striped application against original tiled writer across 512-row boundaries."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import apply_striped as a

w=a.w;np=a.np;rio=a.rio
ROOT=Path(__file__).resolve().parent.parent


def main():
    root=Path(tempfile.mkdtemp(prefix='.striped-ice-water-test-',dir=ROOT/'predictions'))
    shape=(1100,257);rng=np.random.default_rng(42)
    water=rng.integers(0,2,size=shape,dtype='uint8');domain=rng.integers(0,2,size=shape,dtype='uint8')
    label=(rng.random(shape)<.03).astype('uint8')
    prediction=np.where(water,255,rng.choice([65,75,210],size=shape)).astype('uint8')
    prediction[rng.random(shape)<.02]=220
    profile=dict(driver='GTiff',width=shape[1],height=shape[0],count=1,dtype='uint8',nodata=None,
        crs='EPSG:4326',transform=rio.transform.from_origin(0,80,.01,.01),tiled=True,blockxsize=256,blockysize=256,compress='deflate')
    for name,data in [('water',water),('domain',domain),('ice',label),('prediction',prediction)]:
        chosen=dict(profile,nodata=255) if name=='prediction' else profile
        if name=='water':chosen=dict(profile,dtype='float32',nodata=float('nan'),tiled=False,blockysize=1);chosen.pop('blockxsize')
        with rio.open(root/f'{name}.tif','w',**chosen) as dst:dst.write(data.astype(chosen['dtype']),1)
    raw=root/'raw-fixture.txt';raw.write_text('synthetic receipt only, not scientific labels')
    with rio.open(root/'water.tif') as water_src,rio.open(root/'domain.tif') as domain_src,rio.open(root/'ice.tif') as ice_src:
        counts=w.inspect_map(root/'prediction.tif',water_src,domain_src,ice_src)
    source=w.receipt(root/'prediction.tif')
    record=dict(policy=w.POLICY,script_sha256=w.sha(w.SCRIPT),label_policy_sha256=w.sha(w.SCRIPT.with_name('label_ice_policy.py')),
        land_zip=w.receipt(raw),input_manifest=w.receipt(raw),water_mask=w.receipt(root/'water.tif'),land_domain=w.receipt(root/'domain.tif'),
        label_sources={'1000':dict(labels=w.receipt(raw),mapping=w.receipt(raw),mask=w.receipt(root/'ice.tif'))},
        predictions=[dict(source=source,output='D/result.tif',setup='D',age_bp=1000,label_ice_age='1000',audit=counts)])
    for mode in ['original','striped']:
        output=root/mode;output.mkdir();plan=copy.deepcopy(record);plan['output_root']=str(output)
        w.save(output/'water_plan.json',plan);w.save(output/'water_plan.sha256.json',dict(sha256=w.sha(output/'water_plan.json')))
        if mode=='original':w.apply(SimpleNamespace(plan=output/'water_plan.json'))
        else:a.apply(output/'water_plan.json')
    with rio.open(root/'original/D/result.tif') as first,rio.open(root/'striped/D/result.tif') as second:
        assert np.array_equal(first.read(1),second.read(1))
        assert (first.transform,first.crs,first.nodata)==(second.transform,second.crs,second.nodata)
        expected=prediction.copy();ice=(prediction==220)|(label==1)
        expected[(water==1)&(domain==1)&~ice]=210;expected[(water==1)&(domain==0)&~ice]=255;expected[ice]=220
        assert np.array_equal(expected,second.read(1))
    assert w.sha(root/'prediction.tif')==source['sha256']
    try:a.apply(root/'striped/water_plan.json')
    except FileExistsError:pass
    else:raise AssertionError('Duplicate striped application accepted')
    report=dict(passed=True,scientific_maps_processed=0,test_root=str(root),
        checks=['all pixels identical to original writer across multiple 512-row boundaries',
            'float32 row-striped water and tiled uint8 prediction/domain/ice inputs',
            'independent expected classification matches every pixel',
            'same grid/nodata, original hashes retained, duplicate application rejected'])
    (ROOT/'striped-ice-water-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
