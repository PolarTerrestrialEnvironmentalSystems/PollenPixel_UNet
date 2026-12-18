"""Synthetic end-to-end available-D export validation; no scientific maps."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/'.analysis-packages'),str(ROOT/'.water-postprocess-runtime')]
os.environ['PROJ_DATA']=str(ROOT/'.analysis-packages/rasterio/proj_data')
os.environ['GDAL_PAM_ENABLED']='NO'
import numpy as np
import rasterio as rio
from rasterio.transform import from_origin
import fiona
import water_postprocess as w
import test_water_postprocess


def main():
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_water_postprocess))
    assert result.wasSuccessful()
    root=Path(tempfile.mkdtemp(prefix='.ice-water-test-',dir=ROOT/'predictions'))
    source=root/'original';(source/'D').mkdir(parents=True);(source/'B').mkdir()
    (source/'B/sentinel.txt').write_text('unchanged')
    vector=root/'vector';vector.mkdir()
    exterior=[(0,0),(8,0),(8,16),(0,16),(0,0)]
    hole=[(2,2),(2,4),(4,4),(4,2),(2,2)]
    with fiona.open(vector/'ne_50m_land.shp','w',driver='ESRI Shapefile',crs='EPSG:4326',schema={'geometry':'Polygon','properties':{}}) as dst:
        dst.write({'geometry':{'type':'Polygon','coordinates':[exterior,hole]},'properties':{}})
    archive=root/'land.zip'
    with zipfile.ZipFile(archive,'w') as dst:
        for path in vector.iterdir():dst.write(path,arcname=path.name)
    profile=dict(driver='GTiff',width=16,height=16,count=1,dtype='uint8',crs='EPSG:4326',
                 transform=from_origin(0,16,1,1),nodata=255)
    water=np.zeros((16,16),dtype='uint8');water[:,8:]=1;water[12:14,2:4]=1
    water_path=root/'water.tif'
    with rio.open(water_path,'w',**dict(profile,nodata=None)) as dst:dst.write(water,1)
    labels=root/'labels';files=[];hashes={}
    for age in [1000,1500]:
        prediction=np.where(water==1,255,65).astype('uint8');prediction[0,0]=220
        rel=f'D/landcover_LCov{age:05d}_gaussian_overlap128_predicted.tif';path=source/rel
        with rio.open(path,'w',**profile) as dst:dst.write(prediction,1)
        rec=w.receipt(path);hashes[str(path)]=rec['sha256']
        files.append(dict(file=rel,age_bp=age,setup='D',method='gaussian',overlap=128,bytes=rec['bytes'],sha256=rec['sha256']))
        folder=labels/f'LCov_{age}';folder.mkdir(parents=True)
        (folder/'band_classes_new.csv').write_text('band_index,class_code\n1,65.0\n2,220.0\n3,mask\n')
        votes=np.zeros((3,16,16),dtype='uint8');votes[0]=5;votes[2]=1
        for row,col in [(1,1),(12,2),(2,10)]:votes[0,row,col]=0;votes[1,row,col]=5
        with rio.open(folder/'vote_counts_new.tif','w',**dict(profile,count=3,nodata=None)) as dst:dst.write(votes)
    manifest=source/'prediction_manifest_D_recovery.json'
    manifest.write_text(json.dumps(dict(completed_ages={'D':[1000,1500]},files=files)))
    output=root/'processed'
    w.plan(SimpleNamespace(input_root=source,output_root=output,water_mask=water_path,land_zip=archive,
        label_root=labels,manifest=manifest,setups=['D'],available_completed=True,label_workers=2))
    plan=w.read(output/'water_plan.json');assert plan['selected_ages']==[1000,1500]
    w.apply(SimpleNamespace(plan=output/'water_plan.json'))
    completed=w.read(output/'water_completed.json');assert len(completed['files'])==2
    for item in completed['files']:
        with rio.open(output/item['file']) as src:actual=src.read(1);assert src.nodata==255
        assert actual[1,1]==actual[12,2]==actual[2,10]==actual[0,0]==220
        assert actual[13,3]==210 and actual[5,12]==255 and actual[5,5]==65
    assert all(w.sha(path)==digest for path,digest in hashes.items())
    assert (source/'B/sentinel.txt').read_text()=='unchanged'
    try:w.apply(SimpleNamespace(plan=output/'water_plan.json'))
    except FileExistsError:pass
    else:raise AssertionError('Duplicate application accepted')
    report=dict(passed=True,synthetic_root=str(root),scientific_maps_processed=0,
        checks=['eight policy unit tests','Fiona/Rasterio compatibility and land-domain holes',
            'available D subset planning and full pixel-verified application',
            'ice overrides land/freshwater/ocean; freshwater210; ocean255; original model land retained',
            'original and B files unchanged; duplicate writes rejected'])
    (ROOT/'ice-water-available-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
