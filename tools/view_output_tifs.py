#!/usr/bin/env python3
"""Interactive viewer for output GeoTIFFs.

Features:
- loads TIFFs from a directory
- shows multiple files in parallel in a grid
- left/right arrow: previous/next batch
- q: quit
- optional PNG export of previews
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

# Keep class colors aligned with the project preview palette.
CLASS_COLORS = {
    15: (34, 139, 34),
    50: (0, 100, 0),
    65: (144, 238, 144),
    75: (124, 252, 0),
    85: (60, 179, 113),
    90: (0, 128, 128),
    105: (210, 180, 70),
    125: (255, 165, 0),
    130: (210, 105, 30),
    140: (245, 245, 220),
    155: (255, 255, 0),
    165: (255, 20, 147),
    180: (255, 0, 255),
    190: (0, 255, 255),
    205: (100, 149, 237),
    210: (0, 0, 205),
    220: (135, 206, 250),
}


def _build_lut() -> np.ndarray:
    lut = np.full((256, 3), 255, dtype=np.uint8)
    for v, c in CLASS_COLORS.items():
        if 0 <= v < 256:
            lut[v] = c
    return lut


def _natural_key(p: Path) -> tuple:
    name = p.stem
    parts = []
    token = ""
    kind_num = name[:1].isdigit()
    for ch in name:
        if ch.isdigit() == kind_num:
            token += ch
        else:
            parts.append(int(token) if kind_num and token else token)
            token = ch
            kind_num = ch.isdigit()
    if token:
        parts.append(int(token) if kind_num else token)
    return tuple(parts)


def _read_preview_rgb(path: Path, lut: np.ndarray, max_dim: int) -> np.ndarray:
    with rasterio.open(path) as src:
        h, w = src.height, src.width
        factor = max(1, int(max(h, w) / max_dim))
        if factor > 1:
            arr = src.read(
                1,
                out_shape=(int(h / factor), int(w / factor)),
                resampling=Resampling.mode,
            )
        else:
            arr = src.read(1)

        arr = arr.astype(np.uint8)
        rgb = lut[arr]

        nodata = src.nodata
        if nodata is not None:
            rgb[arr == int(nodata)] = 255

    return rgb


def main() -> None:
    parser = argparse.ArgumentParser(description="View output TIFFs in a parallel grid")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output",
        help="Directory containing output .tif files",
    )
    parser.add_argument("--glob", type=str, default="*.tif", help="Glob pattern for TIFF files")
    parser.add_argument("--max-dim", type=int, default=1000, help="Max preview dimension in pixels")
    parser.add_argument("--ncols", type=int, default=2, help="Number of columns in parallel view")
    parser.add_argument("--nrows", type=int, default=2, help="Number of rows in parallel view")
    parser.add_argument(
        "--save-previews-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "imgoutput",
        help="Directory to export preview PNGs",
    )
    args = parser.parse_args()

    files = sorted(args.input_dir.glob(args.glob), key=_natural_key)
    if not files:
        print(f"No TIFFs found in {args.input_dir} with pattern {args.glob}")
        return

    lut = _build_lut()
    previews: list[tuple[Path, np.ndarray]] = []
    for p in files:
        try:
            previews.append((p, _read_preview_rgb(p, lut, args.max_dim)))
        except Exception as exc:
            print(f"[warn] skipped {p.name}: {exc}")

    if not previews:
        print("No readable TIFF previews could be created.")
        return

    from PIL import Image

    args.save_previews_dir.mkdir(parents=True, exist_ok=True)
    for p, rgb in previews:
        out_png = args.save_previews_dir / f"{p.stem}_preview.png"
        Image.fromarray(rgb).save(out_png)
    print(f"Saved {len(previews)} previews to {args.save_previews_dir}")

    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib is required for interactive viewing. Install with: pip install matplotlib")
        return

    ncols = max(1, args.ncols)
    nrows = max(1, args.nrows)
    per_page = ncols * nrows
    total = len(previews)
    max_page = max(0, math.ceil(total / per_page) - 1)
    page = 0

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.0 * ncols, 4.4 * nrows))
    if isinstance(axes, np.ndarray):
        axes_list = list(axes.flat)
    else:
        axes_list = [axes]

    def draw() -> None:
        start = page * per_page
        stop = min(total, start + per_page)
        chunk = previews[start:stop]

        for ax in axes_list:
            ax.clear()
            ax.axis("off")

        for i, (p, rgb) in enumerate(chunk):
            ax = axes_list[i]
            ax.imshow(rgb)
            ax.set_title(p.name, fontsize=10)
            ax.axis("off")

        fig.suptitle(
            f"Output TIFF Viewer | page {page + 1}/{max_page + 1} | files {start + 1}-{stop} of {total}\n"
            f"keys: Left/Right = prev/next, q = quit",
            fontsize=11,
        )
        fig.canvas.draw_idle()

    def on_key(event) -> None:
        nonlocal page
        if event.key in ("right", "pagedown"):
            if page < max_page:
                page += 1
                draw()
        elif event.key in ("left", "pageup"):
            if page > 0:
                page -= 1
                draw()
        elif event.key == "q":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
