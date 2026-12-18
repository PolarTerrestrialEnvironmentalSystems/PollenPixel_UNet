"""One final checkpoint, four stitching variants; no inference CLI fall-through."""
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import rasterio as rio
import torch
import torch.nn.functional as F
from core import categories, compute_tiles, normalize, read_map, sha, save


def gaussian(h, w, sigma=64.):
    yy = np.arange(h, dtype=np.float32)-(h-1)/2
    xx = np.arange(w, dtype=np.float32)-(w-1)/2
    weights = np.exp(-(yy[:,None]**2+xx[None,:]**2)/(2*sigma*sigma)).astype(np.float32)
    return weights/weights.max()


def infer(model, old, plan, spec, directory, method, overlap, device):
    if method not in ('legacy','gaussian') or overlap not in (64,128):
        raise ValueError('Unplanned inference variant')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    inputs, settings = plan['inputs'], spec['settings']
    codes = np.array([int(c) for c in plan['classes']], dtype=np.uint8)
    with ExitStack() as stack:
        rasters = {k:stack.enter_context(rio.open(inputs[k])) for k in
                   ('environment','modern','previous','confidence','water','ice')}
        ref = rasters['environment']
        height,width = ref.height,ref.width
        land = rasters['water'].read(1)==0
        ice = rasters['ice'].read(1)==1
        prediction = np.full((height,width),255,dtype=np.uint8)
        confidence = np.full((height,width),-1,dtype=np.float32)
        coverage = np.zeros((height,width), dtype=bool)
        if method=='legacy':
            scores = np.full((height,width),-1e9,dtype=np.float32)
        else:
            # ~9 GB for 14 classes on the historical grid, below each 64 GB request.
            probabilities = np.zeros((len(codes),height,width), dtype=np.float32)
            weights = np.zeros((height,width),dtype=np.float32)
        windows = list(compute_tiles(width,height,tile=256,overlap=overlap))
        model.eval()
        with torch.no_grad():
            for index,window in enumerate(windows):
                row,col,h,w = int(window.row_off),int(window.col_off),int(window.height),int(window.width)
                sl = np.s_[row:row+h,col:col+w]
                x = normalize(rasters['environment'].read(list(range(1,13)),window=window),plan['mean'],plan['std'])
                maps = {k:read_map(rasters[k],window) for k in ('modern','previous','confidence')}
                cats = categories(maps['modern'],maps['previous'],maps['confidence'],land[sl],
                                  settings,plan['input_classes'],settings['tf_end'])
                tensor = torch.from_numpy(np.concatenate([x,cats])).unsqueeze(0).to(device)
                if h<256 or w<256:
                    tensor=F.pad(tensor,(0,256-w,0,256-h))
                probs = F.softmax(model(tensor),dim=1)[0,:,:h,:w].cpu().numpy()
                if not np.isfinite(probs).all(): raise ValueError('Nonfinite inference probabilities')
                coverage[sl]=True
                if method=='legacy':
                    conf=probs.max(0)
                    score=conf*old.tile_edge_weight(h,w,overlap)
                    update=score>scores[sl]
                    prediction[sl]=np.where(update,codes[probs.argmax(0)],prediction[sl])
                    confidence[sl]=np.where(update,conf,confidence[sl])
                    scores[sl]=np.where(update,score,scores[sl])
                else:
                    blend=gaussian(h,w,plan['gaussian_sigma'])
                    probabilities[:,row:row+h,col:col+w]+=probs*blend[None]
                    weights[sl]+=blend
                if index==0 or (index+1)%500==0 or index+1==len(windows):
                    print(f'{spec["id"]} {method}/{overlap}: {index+1}/{len(windows)} tiles',flush=True)
        if np.any(land&~coverage): raise ValueError('Inference left uncovered land')
        if method=='gaussian':
            # Finalize in row strips to avoid duplicating the full probability cube.
            for row in range(0,height,256):
                end=min(row+256,height)
                if np.any(land[row:end]&(weights[row:end]<=0)): raise ValueError('Missing Gaussian weight')
                probs=probabilities[:,row:end]/np.maximum(weights[row:end][None],1e-12)
                prediction[row:end]=codes[probs.argmax(0)]
                confidence[row:end]=probs.max(0)
            del probabilities,weights
        prediction[~land]=255
        confidence[~land]=-1
        # User policy: prescribed ice wins over water as well as vegetation.
        prediction[ice]=220
        confidence[ice]=-1
        vegetation=land&~ice
        if np.any(~np.isin(prediction[vegetation],codes)) or np.any((confidence[vegetation]<0)|(confidence[vegetation]>1.00001)):
            raise ValueError('Invalid vegetation output')
        if np.any((prediction==220)!=ice): raise ValueError('Prescribed ice not applied exactly')
        tags=dict(model_id=spec['id'],modern_influence=str(settings['modern_influence']),age_bp=str(plan['age_bp']),method=method,overlap=str(overlap),rare_conf_boost='1.0',
                  gaussian_sigma=str(plan['gaussian_sigma']) if method=='gaussian' else 'not_used',
                  ice_mask_sha256=plan['input_receipts']['ice']['sha256'],
                  input_encoding=settings['encoding'],classes=','.join(plan['classes']))
        tags.update(ice_policy=plan['ice_union']['provenance']['policy']['version'],
                    ice_union_id=plan['ice_union']['union_id'],
                    dynamic_mask_sha256=plan['input_receipts']['dynamic_ice']['sha256'],
                    modern_ice_source_sha256=plan['input_receipts']['modern']['sha256'],
                    ice_precedence_over_water='true')
        tags.update(model_version=spec['version'],spatial_fold_sha256=plan['spatial_fold']['geometry_sha256'],
                    normalization_sha256=plan['input_receipts']['stats']['sha256'])
        profile=dict(driver='GTiff',width=width,height=height,count=1,crs=ref.crs,
                     transform=ref.transform,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
        products={}
        for kind,array,dtype,nodata in [('predicted',prediction,'uint8',255),('confidence',confidence,'float32',-1)]:
            path=directory/f'landcover_LCov{plan["age_bp"]}_{kind}.tif'
            with rio.open(path,'w',**profile,dtype=dtype,nodata=nodata) as dst:
                dst.write(array,1)
                dst.update_tags(**tags)
            products[kind]={'file':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
    record={'model_id':spec['id'],'age_bp':plan['age_bp'],'modern_influence':settings['modern_influence'],
            'confidence_semantics':'max averaged class probability' if method=='gaussian' else 'winning tile max softmax probability; winner ranked by edge taper',
            'method':method,'overlap':overlap,'rare_conf_boost':1.,'products':products,
            'ice_pixels':int(ice.sum()),'ice_land_pixels':int((ice&land).sum()),
            'ice_water_pixels':int((ice&~land).sum()),'vegetation_land_pixels':int(vegetation.sum())}
    save(directory/'completed.json',record)
    return record
