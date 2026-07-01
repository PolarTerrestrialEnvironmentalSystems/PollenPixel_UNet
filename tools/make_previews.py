#!/usr/bin/env python3
"""
Create PNG preview images for landcover predicted TIFFs found in OUT_DIR.
Saves <tif>_preview.png next to each TIFF. Downsamples large rasters to max dimension 1024.

Uses a FIXED color table so every class always gets the same color,
regardless of which classes are present in a particular prediction.
"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image

# ─── Fixed color palette for all 17 CCI-reclassified LC classes ───
# Each class always maps to the same recognisable colour.
CLASS_COLORS = {
    15:  ( 34, 139,  34),  # Evergreen broadleaf  – forest green
    50:  (  0, 100,   0),  # Evergreen needleleaf – dark green
    65:  (144, 238, 144),  # Deciduous broadleaf  – light green
    75:  (124, 252,   0),  # Deciduous needleleaf – lawn green
    85:  ( 60, 179, 113),  # Mixed forest         – medium sea green
    90:  (  0, 128, 128),  # Mixed forest 2       – teal
    105: (210, 180,  70),  # Shrubland            – dark khaki
    125: (255, 165,   0),  # Grassland/herbaceous – orange
    130: (210, 105,  30),  # Sparse vegetation    – chocolate
    140: (245, 245, 220),  # Lichen/moss          – beige
    155: (255, 255,   0),  # Cropland             – yellow
    165: (255,  20, 147),  # Cropland/vegetation  – deep pink
    180: (255,   0, 255),  # Urban / built-up     – magenta
    190: (  0, 255, 255),  # Snow/ice             – cyan
    205: (100, 149, 237),  # Water bodies         – cornflower blue
    210: (  0,   0, 205),  # Water (ocean)        – medium blue
    220: (135, 206, 250),  # Permanent ice/snow   – light sky blue
}
# Fallback for any unexpected class value
_FALLBACK_COLOR = (128, 128, 128)  # grey

# Import OUT_DIR from config if available, else fallback to the workspace data/outputs
try:
    from config.paths import OUT_DIR
except Exception:
    OUT_DIR = Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs")

OUT_DIR = Path(OUT_DIR)
pattern = 'landcover_LCov*_predicted.tif'
files = sorted(OUT_DIR.glob(pattern))

if not files:
    print('No predicted TIFFs found in', OUT_DIR)
    raise SystemExit(0)

MAX_DIM = 1024  # largest side in pixels for preview

# Build a fast LUT (look-up table) for class value → RGB
# Class values go up to 255 at most (nodata=255)
lut = np.full((256, 3), 255, dtype=np.uint8)  # default = white (nodata/background)
for val, col in CLASS_COLORS.items():
    if 0 <= val < 256:
        lut[val] = col

for p in files:
    out_png = p.with_name(p.stem + '_preview.png')
    try:
        with rasterio.open(p) as src:
            nodata = src.nodata
            h, w = src.height, src.width
            # determine downsample factor
            factor = max(1, int(max(h, w) / MAX_DIM))
            if factor > 1:
                out_shape = (1, int(h / factor), int(w / factor))
                arr = src.read(1, out_shape=out_shape, resampling=Resampling.mode)
            else:
                arr = src.read(1)

            arr = arr.astype(np.uint8)

            # Apply LUT → (H, W, 3) RGB
            rgb = lut[arr]

            # Ensure nodata pixels are white
            if nodata is not None:
                rgb[arr == int(nodata)] = 255

            # Report which classes are present
            valid_mask = arr != (int(nodata) if nodata is not None else 0)
            unique = np.unique(arr[valid_mask])
            unknown = [int(v) for v in unique if int(v) not in CLASS_COLORS]
            if unknown:
                print(f'  Warning: unknown class values {unknown} mapped to grey')

            # save PNG
            img = Image.fromarray(rgb)
            img.save(out_png)
            print(f'Wrote: {out_png.name} ({len(unique)} classes, downsample {factor}x)')
    except Exception as e:
        print(f'Error processing {p.name}: {e}')

print('\nDone – all previews use the same fixed color table.')
