from pathlib import Path
from core import aligned, mapping, read, sha

def receipt(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))

def check_receipt(item):
    path = Path(item['path'])
    if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
        raise ValueError(f'Input or receipt changed: {path}')
    return path

def inventory(args, ages):
    """Inspect every age's schema, grids and cached mask before writing a suite."""
    import numpy as np
    import rasterio as rio
    from ice import mask_path, read_manifest, SOURCE_NAME
    historical = args.historical_inputs.resolve(strict=True)
    env = historical / 'paleo/modern/all_ENVI_ALA_masked.tif'
    modern = historical / 'paleo/modern/ALA_reclass.tif'
    water = historical / 'paleo/modern/water_mask.tif'
    manifest = args.ice_manifest
    if manifest is None:
        manifest = Path(read(args.ice_source_plan)['data_root']) / 'ice_masks/manifest.json'
    manifest = manifest.resolve(strict=True)
    ice = read_manifest(manifest)
    if ice['source_name'] != SOURCE_NAME:
        raise ValueError('Unexpected ICEM source')
    if sha(water) != ice['water_mask_sha256']:
        raise ValueError('Ice water-mask identity mismatch')
    rows = []
    classes = None
    with rio.open(env) as ref, rio.open(modern) as mod, rio.open(water) as sea:
        aligned(ref, mod)
        aligned(ref, sea)
        if ref.count != 12 or mod.count != 1 or sea.count != 1:
            raise ValueError('Common band count mismatch')
        extra = {'220'}
        for _, window in mod.block_windows(1):
            a = mod.read(1, window=window)
            land = sea.read(1, window=window) == 0
            valid = land & np.isfinite(a) & (a != 255) & (a != -1)
            if mod.nodata is not None:
                valid &= a != mod.nodata
            values = np.unique(a[valid])
            if np.any(values != np.floor(values)) or np.any((values < 0) | (values >= 255)):
                raise ValueError('Invalid modern category')
            extra.update((str(int(c)) for c in values))
        for age in ages:
            folder = args.label_root / f'LCov_{age}'
            labels = folder / 'vote_counts_new.tif'
            csv = folder / 'band_classes_new.csv'
            codes, obs = mapping(csv)
            output = [c for c in codes if c != '220']
            if classes is None:
                classes = output
            if set(output) != set(classes):
                raise ValueError(f'Class vocabulary differs at {age}; resolve policy explicitly before preparation')
            with rio.open(labels) as lab:
                aligned(ref, lab)
                if lab.count != obs:
                    raise ValueError(f'Label band mismatch at {age}')
            mask, _ = mask_path(manifest, age, template=env)
            rows.append(dict(age_bp=age, raw_label_classes=codes, output_classes=classes, labels=receipt(labels), mapping=receipt(csv), dynamic_ice=receipt(mask)))
    return dict(ages=rows, classes=classes, input_classes=classes + sorted(extra - set(classes), key=int), ice_manifest=str(manifest), ice_manifest_receipt=receipt(manifest))

def anchor_confidence(modern, water, target):
    """A deterministic input confidence, not a learned scientific prediction."""
    import numpy as np
    import rasterio as rio
    with rio.open(modern) as src, rio.open(water) as sea:
        profile = src.profile.copy()
        profile.update(count=1, dtype='float32', nodata=-1, compress='deflate')
        with rio.open(target, 'w', **profile) as dst:
            for _, win in src.block_windows(1):
                a = src.read(1, window=win)
                valid = (sea.read(1, window=win) == 0) & np.isfinite(a) & (a != 255) & (a != 220) & (a != -1)
                if src.nodata is not None:
                    valid &= a != src.nodata
                dst.write(np.where(valid, 1.0, -1.0).astype('float32'), 1, window=win)
            dst.update_tags(policy='modern ALA anchor: confidence 1 on valid ice-free land, otherwise -1; not model confidence')
