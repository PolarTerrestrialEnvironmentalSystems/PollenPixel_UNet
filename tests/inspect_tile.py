import numpy as np
import torch
import torch.nn.functional as F
import rasterio as rio
from pathlib import Path
import matplotlib.pyplot as plt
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

BASE_OUT_DIR = Path(OUT_DIR); BASE_OUT_DIR.mkdir(parents=True, exist_ok=True)

def _save_img(name, arr, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    im = plt.imshow(arr)     # do not set any colormap; let matplotlib choose default
    plt.title(name)
    plt.axis("off")

    # --- add a colorbar with min/max labels ---
    cbar = plt.colorbar(im, shrink=0.8)
    cbar.ax.set_ylabel("value", rotation=270, labelpad=15)

    p = out_dir / f"{name}.png"
    plt.savefig(p, bbox_inches="tight", dpi=150)
    plt.close()
    print("saved:", p)

def _percentile_scale(x, p1=2, p2=98):
    lo, hi = np.percentile(x[~np.isnan(x)], [p1, p2])
    if hi <= lo: hi = lo + 1e-6
    x = np.clip((x - lo) / (hi - lo), 0, 1)
    return x

def save_tile_visuals(sample, classes, out_dir: Path):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = sample["x"].numpy()
    y_soft = sample["y_soft"].numpy()
    m = sample["mask"].numpy()
    w = sample["w_obs"].numpy()
    land = sample["land"].numpy()

    H, W = m.shape
    print("Tile stats:",
          "mask>0:", int(m.sum()),
          "obs_px>0:", int((w>0).sum()),
          "mean observers (masked):", float(w[m>0].mean() if m.sum()>0 else 0.0),
          "out_dir:", out_dir)

    # —— Inputs (first 12 bands)
    for b in range(min(x.shape[0], 12)):
        xb = x[b]
        xb_scaled = _percentile_scale(xb)
        _save_img(f"input_band_{b+1}", xb_scaled, out_dir)

    votes_sum = y_soft.sum(axis=0)
    _save_img("mask", m.astype(np.float32), out_dir)
    _save_img("observers_count", _percentile_scale(w), out_dir)
    _save_img("soft_targets_sum", _percentile_scale(votes_sum), out_dir)
    _save_img("land_mask", land, out_dir)
    _save_img("train_mask_obs_land", sample["mask"].numpy(), out_dir)

    argmax = y_soft.argmax(axis=0)
    conf = y_soft.max(axis=0)
    _save_img("target_argmax_class_index", argmax.astype(np.float32) / max(1, len(classes)-1), out_dir)
    _save_img("target_confidence", _percentile_scale(conf), out_dir)

    ys = y_soft.reshape(len(classes), -1)
    eps = 1e-8
    ent = -(ys * np.log(ys + eps)).sum(axis=0).reshape(H, W)
    _save_img("target_entropy", _percentile_scale(ent), out_dir)

    print("observer_count (masked) min/mean/max:",
          float(w[m>0].min() if m.sum()>0 else 0),
          float(w[m>0].mean() if m.sum()>0 else 0),
          float(w[m>0].max() if m.sum()>0 else 0))
    print("target_confidence (masked) mean:",
          float(conf[m>0].mean() if m.sum()>0 else 0))
    print("target_entropy (masked) mean:",
          float(ent[m>0].mean() if m.sum()>0 else 0))
    print("n_classes:", len(classes))


def main():
    classes = load_band_mapping(str(BAND_CSV))
    ds = PaleoTiles(
        label_tif=str(LABEL_TIF),
        sea_mask_tif=str(SEA_MASK_TIF),
        band_map_csv=str(BAND_CSV),
        input_tif=str(INPUT_TIF),
        modern_lc_tif=str(MODERN_LC_TIF),
        c_in = 12,
        tile=256,
        overlap=0,
        dirichlet_prior=DIRICHLET_PRIOR,
        dirichlet_beta=DIRICHLET_BETA,
        dirichlet_alpha_min=DIRICHLET_ALPHA_MIN,
        dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
    )

    chosen = None
    for item in (ds[i] for i in range(len(ds))):
        if item["mask"].sum() > 0:
            chosen = item
            break
    if chosen is None:
        raise RuntimeError("No supervised tile found. Check masks / labels.")

    save_tile_visuals(chosen, classes, BASE_OUT_DIR)

if __name__ == "__main__":
    main()
