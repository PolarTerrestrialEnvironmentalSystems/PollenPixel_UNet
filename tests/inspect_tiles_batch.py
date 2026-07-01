"""
Iterate through supervised tiles and export the same diagnostics as inspect_tile,
saving each tile's outputs in its own subdirectory.
"""
import argparse
from pathlib import Path

from data.dataloader import PaleoTiles
from utils.dist_matrix import load_band_mapping
from config.paths import (
    LABEL_TIF,
    SEA_MASK_TIF,
    BAND_CSV,
    INPUT_TIF,
    OUT_DIR,
    MODERN_LC_TIF,
    DIRICHLET_PRIOR,
    DIRICHLET_BETA,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_ALPHA_MAX,
)
from tests.inspect_tile import save_tile_visuals


def build_dataset():
    return PaleoTiles(
        label_tif=str(LABEL_TIF),
        sea_mask_tif=str(SEA_MASK_TIF),
        band_map_csv=str(BAND_CSV),
        input_tif=str(INPUT_TIF),
        modern_lc_tif=str(MODERN_LC_TIF),
        c_in=12,
        tile=256,
        overlap=0,
        dirichlet_prior=DIRICHLET_PRIOR,
        dirichlet_beta=DIRICHLET_BETA,
        dirichlet_alpha_min=DIRICHLET_ALPHA_MIN,
        dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
    )


def main():
    parser = argparse.ArgumentParser(description="Batch tile inspection utility.")
    parser.add_argument("--max-tiles", type=int, default=5,
                        help="Maximum number of supervised tiles to export.")
    parser.add_argument("--start-index", type=int, default=0,
                        help="Dataset index to start scanning from.")
    parser.add_argument("--out-root", type=str, default=str(Path(OUT_DIR) / "batch_tiles"),
                        help="Root directory where per-tile folders will be created.")
    args = parser.parse_args()

    classes = load_band_mapping(str(BAND_CSV))
    ds = build_dataset()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    saved = 0
    for idx in range(args.start_index, len(ds)):
        item = ds[idx]
        if item["mask"].sum() <= 0:
            continue
        tile_dir = out_root / f"tile_{idx:05d}"
        save_tile_visuals(item, classes, tile_dir)
        saved += 1
        if saved >= args.max_tiles:
            break

    if saved == 0:
        raise RuntimeError("No supervised tiles were found in the scanned range.")
    print(f"Saved {saved} tile visualization sets under {out_root}")


if __name__ == "__main__":
    main()
