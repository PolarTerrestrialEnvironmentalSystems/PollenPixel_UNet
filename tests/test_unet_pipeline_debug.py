#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np
import rasterio as rio
import torch

from config.paths2 import (
    INPUT_TIF,
    MODERN_LC_TIF,
    SEA_MASK_TIF,
    DIST_CSV,
    paleo_band_csv,
    paleo_label_tif,
)

from config.paths2 import (
    DIRICHLET_ALPHA_MAX,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_BETA,
    OVERLAP,
    TILE_SIZE,
)

from data.dataloader import PaleoTiles
from utils.dist_matrix2 import load_band_mapping


# Match training script constants
N_CLIMATE_BANDS = 12
N_INPUT_BANDS = 13
ALPHA0_SHARP = 0.05
DIRICHLET_PRIOR_SHARP = 0.3
AUGMENT = False


def inspect_band_csv(year: int):
    print("\n" + "=" * 80)
    print("1. CHECK BAND CSV / CLASS CODES")
    print("=" * 80)

    band_csv = paleo_band_csv(year)
    classes = load_band_mapping(str(band_csv))
    class_codes = np.array([int(c) for c in classes])

    print("band_csv:", band_csv)
    print("classes:", classes)
    print("class_codes:", class_codes.tolist())
    print("n_classes:", len(class_codes))
    print("min:", class_codes.min())
    print("max:", class_codes.max())
    print("contains 210:", 210 in class_codes.tolist())
    print("contains duplicates:", len(class_codes) != len(set(class_codes.tolist())))

    bad_uint8 = class_codes[class_codes != class_codes.astype(np.uint8)]
    print("uint8 overflow risk:", bad_uint8.tolist())

    return classes, class_codes


def inspect_dataset(year: int):
    print("\n" + "=" * 80)
    print("2. CHECK PALEOTILES INPUT SHAPE / VALUES")
    print("=" * 80)

    label_tif = paleo_label_tif(year)
    band_csv = paleo_band_csv(year)

    dataset = PaleoTiles(
        label_tif=str(label_tif),
        sea_mask_tif=str(SEA_MASK_TIF),
        band_map_csv=str(band_csv),
        input_tif=str(INPUT_TIF),
        modern_lc_tif=str(MODERN_LC_TIF),
        c_in=N_CLIMATE_BANDS,
        tile=TILE_SIZE,
        overlap=OVERLAP,
        alpha0=ALPHA0_SHARP,
        dirichlet_prior=DIRICHLET_PRIOR_SHARP,
        dirichlet_beta=DIRICHLET_BETA,
        dirichlet_alpha_min=DIRICHLET_ALPHA_MIN,
        dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
        augment=AUGMENT,
    )

    print("dataset length:", len(dataset))

    s = dataset[0]
    x = s["x"]

    print("sample x shape:", tuple(x.shape))
    print("expected:", (N_INPUT_BANDS, TILE_SIZE, TILE_SIZE))

    if x.shape[0] != N_INPUT_BANDS:
        print("ERROR: wrong number of input channels")
    else:
        print("OK: input channel count matches model expectation")

    print("x dtype:", x.dtype)
    print("x min:", float(torch.nanmin(x)))
    print("x max:", float(torch.nanmax(x)))
    print("x mean:", float(torch.nanmean(x)))
    print("x std:", float(torch.std(x)))

    print("mask shape:", tuple(s["mask"].shape))
    print("mask sum:", float(s["mask"].sum()))

    print("y_soft shape:", tuple(s["y_soft"].shape))
    print("y_soft class count:", s["y_soft"].shape[0])

    return dataset


def inspect_raw_raster_band_count():
    print("\n" + "=" * 80)
    print("3. CHECK RAW INPUT RASTER BAND COUNT")
    print("=" * 80)

    with rio.open(str(INPUT_TIF)) as src:
        print("INPUT_TIF:", INPUT_TIF)
        print("width, height:", src.width, src.height)
        print("band count:", src.count)
        print("dtype:", src.dtypes)
        print("nodata:", src.nodata)

        if src.count < N_CLIMATE_BANDS:
            print("ERROR: input raster has fewer bands than expected")
        else:
            print("OK: input raster has at least", N_CLIMATE_BANDS, "bands")

        win = rio.windows.Window(0, 0, min(256, src.width), min(256, src.height))

        x_old = src.read(
            indexes=list(range(1, N_CLIMATE_BANDS)),
            window=win,
        )

        x_new = src.read(
            indexes=list(range(1, N_CLIMATE_BANDS + 1)),
            window=win,
        )

        print("old indexing shape range(1, c_in):", x_old.shape)
        print("new indexing shape range(1, c_in + 1):", x_new.shape)

        if x_old.shape[0] == 11:
            print("NOTE: old indexing reads only 11 climate bands when c_in=12")

        if x_new.shape[0] == 12:
            print("OK: new indexing reads 12 climate bands")


def inspect_prediction_file(pred_tif: str, class_codes):
    print("\n" + "=" * 80)
    print("4. CHECK EXISTING PREDICTION FILE")
    print("=" * 80)

    pred_tif = Path(pred_tif)

    if not pred_tif.exists():
        print("Prediction file does not exist:", pred_tif)
        return

    with rio.open(str(pred_tif)) as src:
        arr = src.read(1)
        print("pred_tif:", pred_tif)
        print("dtype:", arr.dtype)
        print("nodata:", src.nodata)

    unique = np.unique(arr)
    allowed = set(int(c) for c in class_codes)
    found = set(int(v) for v in unique)
    unexpected = found - allowed - {255, 65535}

    print("unique values:", unique.tolist())
    print("allowed class codes:", sorted(allowed))
    print("unexpected values:", sorted(unexpected))
    print("contains 210:", 210 in found)
    print("pixels == 210:", int((arr == 210).sum()))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python test_unet_pipeline_debug.py YEAR [PRED_TIF]")

    year = int(sys.argv[1])

    classes, class_codes = inspect_band_csv(year)
    inspect_raw_raster_band_count()
    inspect_dataset(year)

    if len(sys.argv) >= 3:
        inspect_prediction_file(sys.argv[2], class_codes)


if __name__ == "__main__":
    main()