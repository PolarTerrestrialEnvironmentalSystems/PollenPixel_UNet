#!/usr/bin/env python3
"""
Create an animated GIF showing land cover change across all predicted timeslices.

Usage:
    python tools/make_gif.py                    # default: all slices, 1024px max
    python tools/make_gif.py --max-dim 1600     # higher resolution
    python tools/make_gif.py --fps 4            # slower (default 6)
    python tools/make_gif.py --step 2           # every 2nd slice (faster)
"""
import argparse
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image, ImageDraw, ImageFont

# ─── Fixed color palette (same as make_previews.py) ───
CLASS_COLORS = {
    15:  ( 34, 139,  34),
    50:  (  0, 100,   0),
    65:  (144, 238, 144),
    75:  (124, 252,   0),
    85:  ( 60, 179, 113),
    90:  (  0, 128, 128),
    105: (210, 180,  70),
    125: (255, 165,   0),
    130: (210, 105,  30),
    140: (245, 245, 220),
    155: (255, 255,   0),
    165: (255,  20, 147),
    180: (255,   0, 255),
    190: (  0, 255, 255),
    205: (100, 149, 237),
    210: (  0,   0, 205),
    220: (135, 206, 250),
}

# Build LUT
LUT = np.full((256, 3), 255, dtype=np.uint8)
for val, col in CLASS_COLORS.items():
    if 0 <= val < 256:
        LUT[val] = col

OUT_DIR = Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs")


def year_from_path(p: Path) -> int:
    m = re.search(r"LCov(\d+)_predicted", p.name)
    return int(m.group(1)) if m else 0


def tif_to_frame(path: Path, max_dim: int) -> np.ndarray:
    """Read a predicted TIF and return an RGB numpy array."""
    with rasterio.open(path) as src:
        h, w = src.height, src.width
        factor = max(1, int(max(h, w) / max_dim))
        if factor > 1:
            out_h, out_w = h // factor, w // factor
            arr = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.mode)
        else:
            arr = src.read(1)
        nodata = src.nodata

    arr = arr.astype(np.uint8)
    rgb = LUT[arr]

    if nodata is not None:
        rgb[arr == int(nodata)] = 255

    return rgb


def add_label(img: Image.Image, text: str) -> Image.Image:
    """Burn a year label into the top-left corner."""
    draw = ImageDraw.Draw(img)
    # Try to use a larger font, fall back to default
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 28)
        except Exception:
            font = ImageFont.load_default()

    x, y = 10, 10
    # Draw shadow for readability
    draw.text((x + 2, y + 2), text, fill=(0, 0, 0), font=font)
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    return img


def main():
    parser = argparse.ArgumentParser(description="Create land cover change GIF")
    parser.add_argument("--max-dim", type=int, default=1024, help="Max image dimension (default 1024)")
    parser.add_argument("--fps", type=int, default=6, help="Frames per second (default 6)")
    parser.add_argument("--step", type=int, default=1, help="Use every Nth slice (default 1 = all)")
    parser.add_argument("--output", type=str, default=None, help="Output GIF path")
    args = parser.parse_args()

    # Find all predicted TIFs
    files = sorted(OUT_DIR.glob("landcover_LCov*_predicted.tif"), key=year_from_path)
    if not files:
        print("No predicted TIFs found in", OUT_DIR)
        return

    # Apply step
    if args.step > 1:
        files = files[::args.step]

    out_path = args.output or str(OUT_DIR / "landcover_animation.gif")

    print(f"Creating GIF from {len(files)} frames (max_dim={args.max_dim}, fps={args.fps})")
    print(f"  First: {files[0].name}  →  Last: {files[-1].name}")

    frames: list[Image.Image] = []
    for i, p in enumerate(files):
        year = year_from_path(p)
        rgb = tif_to_frame(p, args.max_dim)
        img = Image.fromarray(rgb)

        # Add year label  (years are "years before present")
        label = f"{year} BP"
        img = add_label(img, label)

        frames.append(img)

        if (i + 1) % 20 == 0 or (i + 1) == len(files):
            print(f"  Processed {i+1}/{len(files)}: LCov_{year}")

    # Save GIF
    duration_ms = int(1000 / args.fps)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,  # infinite loop
        optimize=False,
    )

    size_mb = Path(out_path).stat().st_size / 1e6
    print(f"\n✓ GIF gespeichert: {out_path} ({size_mb:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
