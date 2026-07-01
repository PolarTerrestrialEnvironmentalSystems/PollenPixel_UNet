#!/usr/bin/env python3
"""
Sequential Timeslice Training
==============================
Trainiert für jede Timeslice ein eigenes UNet.

Input-Bänder (14 statt 13):
  - 12 Klima/Topografie-Bänder  (aus all_ENVI_ALA_masked.tif)
  - 1  modernes Land Cover       (aus ALA_reclass.tif)
  - 1  vorhergesagtes LC der VORHERIGEN Timeslice

Kette: Modern → LCov_1000 → LCov_1500 → ... → LCov_59500

Usage:
    python train_timeslices06.py                           # alle Slices, skip existing
    python train_timeslices06.py --no-skip                 # alles neu trainieren
    python train_timeslices06.py --steps 4000              # mehr Steps pro Slice
    python train_timeslices06.py --workers 4               # DataLoader workers
    python train_timeslices06.py --slices 1000 1500 2000   # nur bestimmte Slices
    python train_timeslices06.py --inference-only          # nur Inference, skip Training
"""

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio as rio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler, random_split

# ── project imports ──────────────────────────────────────────────────────────
from config.paths2 import (
    BAND_CSV,
    DIRICHLET_ALPHA_MAX,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_BETA,
    DIST_CSV,
    INPUT_TIF,
    MODERN_LC_TIF,
    OUT_DIR,
    OVERLAP,
    PALEO_ROOT,
    SEA_MASK_TIF,
    TILE_SIZE,
    paleo_band_csv,
    paleo_label_tif,
)
from data.dataloader import PaleoTiles, compute_tiles
from losses.paleo import PaleoCompositeLoss
from models.unet import UNet
from utils.dist_matrix2 import (
    build_aligned_distance,
    load_band_mapping,
    load_distance_csv,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config defaults (can be overridden via CLI)
# ─────────────────────────────────────────────────────────────────────────────
BATCH_SIZE            = 8
LR                    = 3e-3
MAX_STEPS             = 1500
LOG_EVERY             = 100
SAVE_EVERY            = 500
LAMBDAS               = (1.0, 0.3, 1.5, 0.3, 0.1)  # CE, dist, focal, dice, dirichlet
AUGMENT               = True
DIRICHLET_PRIOR_SHARP = 0.3
ALPHA0_SHARP          = 0.05
N_INPUT_BANDS_CHAIN      = 14   # 12 climate + 1 modern LC + 1 prev predicted LC
N_INPUT_BANDS_SPECIALIST = 13   # rare specialist: climate + modern LC only (no prev-LC)
N_CLIMATE_BANDS          = 12
PRED_TILE             = 256
PRED_OVERLAP          = 128

# Stability defaults (implementing stabilization toolbox)
WARM_START                    = True
LATE_LR_DECAY_START_YEAR      = 10000
LATE_LR_DECAY_GAMMA           = 1.00
LATE_LR_DECAY_INTERVAL        = 2000
CONF_GATING_THRESHOLD         = 0.50
CLASS_WEIGHT_EMA              = 0.0
MIN_VALID_PIXELS              = 30_000_000
MIN_VALID_SCALE_STEPS         = 0.45
LAMBDA_TEMPORAL               = 0.18
TEMPORAL_CONF_THRESH          = 0.60
TEACHER_FORCING_START         = 0.35
TEACHER_FORCING_END           = 0.08
MODERN_DECAY_START_YEAR       = 0
MODERN_DECAY_END_YEAR         = 60000
MODERN_INFLUENCE_MIN          = 0.10
MODERN_BAND_SCALE             = 0.20
PREV_BAND_SCALE               = 0.35
LATE_ENSEMBLE_START_YEAR      = 45000
LATE_ENSEMBLE_SEEDS           = 1
FIXED_EVAL_SAMPLES            = 32
USE_RARE_SPECIALIST           = True
RARE_SPECIALIST_STEPS_FRAC    = 0.50
RARE_SPECIALIST_BOOST         = 3.0
RARE_NONRARE_WEIGHT           = 0.60
RARE_SPECIALIST_LR_SCALE      = 0.35
RARE_OVERLAY_ALPHA            = 0.65
RARE_OVERLAY_CONF             = 0.55

# Rare-class detection improvements
FOCAL_GAMMA                   = 3.0   # Focal loss exponent (higher → focus on hard pixels)
USE_HARD_NEG_MINING           = True  # Extra loss weight on misclassified rare pixels
HNM_STRENGTH                  = 3.0   # How much to upweight hard rare-class errors
RARE_CONF_BOOST               = 1.5   # Multiply rare-class probs by this before argmax in inference


def climate_stats_path() -> Path:
    return OUT_DIR / "climate_stats.npz"


def compute_or_load_climate_stats() -> tuple[np.ndarray, np.ndarray]:
    """Global climate band mean/std for consistent normalization across tiles."""
    path = climate_stats_path()
    if path.exists():
        stats = np.load(path)
        return stats["mean"].astype(np.float32), stats["std"].astype(np.float32)

    nodata_input = 214748368
    mean = np.zeros(N_CLIMATE_BANDS, dtype=np.float64)
    m2 = np.zeros(N_CLIMATE_BANDS, dtype=np.float64)
    count = np.zeros(N_CLIMATE_BANDS, dtype=np.float64)

    with rio.open(INPUT_TIF) as src:
        for _, win in src.block_windows(1):
            x = src.read(
                indexes=list(range(1, N_CLIMATE_BANDS + 1)),
                window=win,
            ).astype(np.float64)
            x[x == nodata_input] = np.nan

            for b in range(N_CLIMATE_BANDS):
                vals = x[b]
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue

                batch_count = vals.size
                batch_mean = vals.mean()
                batch_var = vals.var()

                delta = batch_mean - mean[b]
                total = count[b] + batch_count
                mean[b] += delta * batch_count / total
                m2[b] += batch_var * batch_count + delta * delta * count[b] * batch_count / total
                count[b] = total

    std = np.sqrt(m2 / np.maximum(count, 1.0))
    std = np.where(std < 1e-6, 1.0, std)

    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    np.savez(path, mean=mean32, std=std32)
    return mean32, std32


def normalize_climate_bands(x: np.ndarray, climate_mean: np.ndarray, climate_std: np.ndarray) -> np.ndarray:
    """Normalize [C,H,W] climate input with global per-band statistics."""
    eps = 1e-6
    stats_mean = np.asarray(climate_mean, dtype=np.float32).reshape(-1, 1, 1)
    stats_std = np.asarray(climate_std, dtype=np.float32).reshape(-1, 1, 1)
    stats_std = np.where(stats_std < eps, 1.0, stats_std)
    x = (x - stats_mean) / (stats_std + eps)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def tile_edge_weight(height: int, width: int, overlap: int) -> np.ndarray:
    """Center-favoring tile weight for seam-reduced overlap composition."""
    ramp = max(1, overlap // 2)
    min_w = 0.2

    wy = np.ones(height, dtype=np.float32)
    wx = np.ones(width, dtype=np.float32)
    if ramp > 0:
        y_edge = min(ramp, height // 2)
        x_edge = min(ramp, width // 2)
        if y_edge > 0:
            ry = np.linspace(min_w, 1.0, y_edge, endpoint=True, dtype=np.float32)
            wy[:y_edge] = ry
            wy[-y_edge:] = ry[::-1]
        if x_edge > 0:
            rx = np.linspace(min_w, 1.0, x_edge, endpoint=True, dtype=np.float32)
            wx[:x_edge] = rx
            wx[-x_edge:] = rx[::-1]
    return np.outer(wy, wx)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_valid_timeslices() -> list[int]:
    """Sorted list of timeslice years that have vote_counts.tif + band_classes.csv."""
    valid: list[int] = []
    for d in PALEO_ROOT.glob("LCov_*"):
        if not d.is_dir():
            continue
        name = d.name.replace("LCov_", "")
        if (d / "vote_counts.tif").exists() and (d / "band_classes.csv").exists():
            try:
                valid.append(int(name))
            except ValueError:
                print(f"  ⚠ Überspringe: {d.name} (kein int-Name)")
    return sorted(valid)


def predicted_tif_path(year: int) -> Path:
    return OUT_DIR / f"landcover_LCov{year}_predicted.tif"


def confidence_tif_path(year: int) -> Path:
    return OUT_DIR / f"landcover_LCov{year}_confidence.tif"


def checkpoint_path(year: int) -> Path:
    return OUT_DIR / f"unet_LCov{year}_chain_final.pt"


def checkpoint_seed_path(year: int, seed: int) -> Path:
    return OUT_DIR / f"unet_LCov{year}_chain_seed{seed}_final.pt"


def checkpoint_rare_path(year: int) -> Path:
    return OUT_DIR / f"unet_LCov{year}_rare_specialist_final.pt"


def apply_rare_overlay(
    base_probs: torch.Tensor,
    rare_probs: torch.Tensor | None,
    rare_class_ids: list[int] | None,
    alpha: float,
    conf_thresh: float,
) -> torch.Tensor:
    """Blend rare-class probabilities from specialist model onto base model output."""
    if rare_probs is None or not rare_class_ids:
        return base_probs

    out = base_probs.clone()
    alpha_f = float(np.clip(alpha, 0.0, 1.0))
    conf_t = float(np.clip(conf_thresh, 0.0, 1.0))
    rare_idx = torch.as_tensor(rare_class_ids, device=base_probs.device, dtype=torch.long)

    base_rare = base_probs.index_select(1, rare_idx)
    rare_rare = rare_probs.index_select(1, rare_idx)
    blended_rare = (1.0 - alpha_f) * base_rare + alpha_f * rare_rare

    rare_conf = rare_rare.amax(dim=1, keepdim=True)
    base_conf = base_probs.amax(dim=1, keepdim=True)
    use_rare = (rare_conf >= conf_t) & (rare_conf >= base_conf)

    out[:, rare_idx] = torch.where(use_rare.expand_as(blended_rare), blended_rare, base_rare)
    out = out / out.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return out


def _init_specialist_from_main(main_model, n_bands: int, n_classes: int, device):
    """Create a 13-band rare-specialist UNet, warm-starting from the main model.

    All layers except the first encoder conv (which depends on input channel count)
    are copied exactly.  For the input-channel-sensitive weights (enc1.conv1 and
    enc1.proj), we take the first *n_bands* input channels from the main model,
    dropping the final 'prev-predicted-LC' channel that the specialist doesn't see.
    """
    spec = UNet(in_ch=n_bands, classes=n_classes, base=64).to(device)
    main_sd = main_model.state_dict()
    spec_sd = spec.state_dict()
    for k, v in spec_sd.items():
        if k not in main_sd:
            continue
        ms = main_sd[k]
        if ms.shape == v.shape:
            spec_sd[k] = ms.clone()
        elif ms.shape[0] == v.shape[0] and ms.shape[2:] == v.shape[2:]:
            # Input-channel dimension differs: take first n_bands channels
            spec_sd[k] = ms[:, :n_bands].clone()
    spec.load_state_dict(spec_sd)
    return spec


def get_previous_prediction_tif(year: int, chain: list[int]) -> Path:
    """Previous prediction TIF. For the first slice → Modern LC."""
    idx = chain.index(year)
    if idx == 0:
        return MODERN_LC_TIF
    prev_year = chain[idx - 1]
    prev_tif = predicted_tif_path(prev_year)
    if not prev_tif.exists():
        raise FileNotFoundError(
            f"Vorherige Prediction fehlt: {prev_tif}\n"
            f"Timeslice {prev_year} muss zuerst trainiert werden!"
        )
    return prev_tif


def get_previous_confidence_tif(year: int, chain: list[int]) -> Path | None:
    idx = chain.index(year)
    if idx == 0:
        return None
    prev_year = chain[idx - 1]
    conf_tif = confidence_tif_path(prev_year)
    if conf_tif.exists():
        return conf_tif
    return None


def lr_for_year(base_lr: float, year: int, start_year: int, gamma: float, interval: int) -> float:
    """Decay LR for late slices to reduce instability on sparse labels."""
    if year < start_year:
        return base_lr
    k = max(0, (year - start_year) // max(1, interval))
    return base_lr * (gamma ** k)


def modern_influence_for_year(
    year: int,
    start_year: int = MODERN_DECAY_START_YEAR,
    end_year: int = MODERN_DECAY_END_YEAR,
    min_influence: float = MODERN_INFLUENCE_MIN,
) -> float:
    """Linearly decay modern-LC influence for older slices."""
    min_inf = float(np.clip(min_influence, 0.0, 1.0))
    if year <= start_year:
        return 1.0
    if end_year <= start_year:
        return min_inf
    if year >= end_year:
        return min_inf
    t = (year - start_year) / float(end_year - start_year)
    return float(np.clip(1.0 - t * (1.0 - min_inf), min_inf, 1.0))


def compute_class_weights(dataset, classes):
    """Timeslice-adaptive class weights from soft targets on valid pixels."""
    class_mass = np.zeros(len(classes), dtype=np.float64)
    total_mass = 0.0
    for i in range(len(dataset)):
        s = dataset[i]
        m = s["mask"].numpy() > 0
        if m.sum() < 10:
            continue
        y_soft = s["y_soft"].numpy().astype(np.float64)
        w_obs = s.get("w_obs", torch.ones_like(s["mask"])).numpy().astype(np.float64)
        pix_w = (m.astype(np.float64) * np.clip(w_obs, 0.0, None))[None, ...]
        class_mass += (y_soft * pix_w).sum(axis=(1, 2))
        total_mass += float((m.astype(np.float64) * np.clip(w_obs, 0.0, None)).sum())

    freq = class_mass / (total_mass + 1e-8)
    freq = np.clip(freq, 1e-6, None)
    raw_weights = 1.0 / freq
    cw = np.log1p(raw_weights)
    cw = cw / cw.mean()
    cw = np.clip(cw, 0.5, 15.0)
    return cw, freq, class_mass, int(total_mass)


def shape_class_weights(
    cw: np.ndarray,
    *,
    power: float = 1.0,
    min_w: float = 0.5,
    max_w: float = 15.0,
) -> np.ndarray:
    """Re-shape normalized class weights with a controllable exponent and clip."""
    out = np.asarray(cw, dtype=np.float64)
    p = max(1e-3, float(power))
    if abs(p - 1.0) > 1e-8:
        out = np.power(np.clip(out, 1e-8, None), p)
        out = out / (np.mean(out) + 1e-8)
    out = np.clip(out, float(min_w), float(max_w))
    return out.astype(np.float32)


def make_rare_sampler(
    dataset,
    subset_indices,
    rare_class_mask: np.ndarray,
    *,
    strength: float = 2.0,
    min_weight: float = 1.0,
    max_weight: float = 8.0,
):
    """Build per-tile sampling weights that oversample tiles rich in rare classes."""
    rare_ids = np.where(np.asarray(rare_class_mask, dtype=bool))[0]
    if rare_ids.size == 0:
        return None

    raw_scores = np.zeros(len(subset_indices), dtype=np.float64)
    for j, idx in enumerate(subset_indices):
        s = dataset[int(idx)]
        m = s["mask"].numpy() > 0
        if m.sum() < 10:
            continue
        y = s["y_soft"].numpy().astype(np.float64)
        w_obs = s.get("w_obs", torch.ones_like(s["mask"])).numpy().astype(np.float64)
        valid_w = (m.astype(np.float64) * np.clip(w_obs, 0.0, None))
        denom = valid_w.sum()
        if denom <= 0:
            continue
        rare_mass = y[rare_ids].sum(axis=0)
        raw_scores[j] = float((rare_mass * valid_w).sum() / (denom + 1e-8))

    pos = raw_scores[raw_scores > 0]
    if pos.size == 0:
        return None

    ref = float(np.median(pos)) + 1e-8
    weights = 1.0 + float(strength) * np.sqrt(np.clip(raw_scores / ref, 0.0, None))
    weights = np.clip(weights, float(min_weight), float(max_weight)).astype(np.float32)
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(weights),
        replacement=True,
    )


def add_rare_centered_windows(
    dataset,
    label_tif: str | Path,
    rare_class_codes: list[int],
    tile_size: int,
    max_extra_per_class: int = 60,
) -> int:
    """Append tile windows centered on rare-class pixel locations to dataset.windows.

    Complementary to rare-tile oversampling: instead of upweighting existing
    random tiles, this creates *new* tiles placed exactly over rare-class pixels
    so those classes always appear near the tile center (where blend weight is
    highest).  Returns the number of extra windows added.
    """
    import random as _rnd

    if not rare_class_codes:
        return 0

    raster_w = dataset.width
    raster_h = dataset.height
    half = tile_size // 2
    class_code_arr = np.array([int(c) for c in dataset.band_map], dtype=np.int32)
    n_cls = len(class_code_arr)

    # Read vote-count bands and compute dominant class per pixel.
    with rio.open(str(label_tif)) as L:
        class_votes = L.read(list(range(1, n_cls + 1))).astype(np.float32)  # [C, H, W]

    argmax_map = class_votes.argmax(axis=0)  # [H, W], values 0..n_cls-1
    has_votes = class_votes.sum(axis=0) > 0   # exclude pixels with no observers

    new_windows = []
    for code in rare_class_codes:
        idx = np.where(class_code_arr == code)[0]
        if len(idx) == 0:
            continue
        ci = int(idx[0])
        rows, cols = np.where((argmax_map == ci) & has_votes)
        if len(rows) == 0:
            continue
        n_sample = min(len(rows), max_extra_per_class)
        chosen = _rnd.sample(range(len(rows)), n_sample)
        for k in chosen:
            r, c = int(rows[k]), int(cols[k])
            r0 = int(np.clip(r - half, 0, max(0, raster_h - tile_size)))
            c0 = int(np.clip(c - half, 0, max(0, raster_w - tile_size)))
            new_windows.append(Window(c0, r0, tile_size, tile_size))

    dataset.windows.extend(new_windows)
    return len(new_windows)


# ─────────────────────────────────────────────────────────────────────────────
# Extended DataLoader: adds previous prediction as 14th input band
# ─────────────────────────────────────────────────────────────────────────────

class PaleoTilesChain(PaleoTiles):
    """PaleoTiles + previous-timeslice predicted LC as extra input band.

    IMPORTANT: The prev_lc band is added BEFORE augmentation so that
    flips/rotations are applied consistently to all 14 bands.
    We override __getitem__ to:
      1. Temporarily disable augmentation in the parent
      2. Get the un-augmented sample
      3. Append the prev_lc band
      4. Apply augmentation ourselves to the complete sample
      5. Call .contiguous() to avoid read-only tensor views
    """

    def __init__(
        self,
        prev_pred_tif,
        prev_conf_tif: str | Path | None = None,
        conf_gate: float = CONF_GATING_THRESHOLD,
        teacher_forcing_ratio: float = 0.0,
        modern_influence: float = 1.0,
        modern_band_scale: float = MODERN_BAND_SCALE,
        prev_band_scale: float = PREV_BAND_SCALE,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.prev_pred_tif = str(prev_pred_tif)
        self.prev_conf_tif = str(prev_conf_tif) if prev_conf_tif is not None else None
        self.conf_gate = float(conf_gate)
        self.teacher_forcing_ratio = float(teacher_forcing_ratio)
        self.modern_influence = float(np.clip(modern_influence, 0.0, 1.0))
        self.modern_band_scale = float(np.clip(modern_band_scale, 0.0, 2.0))
        self.prev_band_scale = float(np.clip(prev_band_scale, 0.0, 2.0))
        with rio.open(self.prev_pred_tif) as P:
            assert (P.width, P.height) == (self.width, self.height), (
                f"prev_pred size mismatch: {(P.width, P.height)} vs "
                f"{(self.width, self.height)}"
            )

    def __getitem__(self, i):
        import random as _rnd

        # Temporarily disable parent augmentation so we can do it after
        # adding the prev_lc band.
        orig_augment = self.augment
        self.augment = False
        sample = super().__getitem__(i)
        self.augment = orig_augment

        win = self.windows[i]

        # Read previous prediction band
        with rio.open(self.prev_pred_tif) as P:
            prev_lc = P.read(1, window=win).astype(np.float32).copy()
            nodata = P.nodata
            if nodata is not None:
                prev_lc[prev_lc == nodata] = -1.0

        prev_conf = None
        if self.prev_conf_tif:
            with rio.open(self.prev_conf_tif) as C:
                prev_conf = C.read(1, window=win).astype(np.float32).copy()
                c_nodata = C.nodata
                if c_nodata is not None:
                    prev_conf[prev_conf == c_nodata] = -1.0

        modern = sample["modern_lc"].squeeze(0).numpy().astype(np.float32)
        mod_inf = float(np.clip(self.modern_influence, 0.0, 1.0))

        # Scale modern input channel to avoid overpowering normalized climate bands.
        if sample["x"].shape[0] >= (N_CLIMATE_BANDS + 1):
            sample["x"][-1:] = sample["x"][-1:] * self.modern_band_scale

        # Confidence-gating: in low-confidence areas, lean on modern LC.
        if prev_conf is not None:
            low_conf = prev_conf < self.conf_gate
            modern_blend = ((1.0 - mod_inf) * prev_lc + mod_inf * modern).astype(np.float32)
            prev_lc = np.where(low_conf, modern_blend, prev_lc)

        # Scheduled teacher forcing: blend previous prediction with modern LC.
        tf = float(np.clip(self.teacher_forcing_ratio, 0.0, 1.0)) * mod_inf
        if tf > 0:
            prev_lc = ((1.0 - tf) * prev_lc + tf * modern).astype(np.float32)

        prev_band_input = torch.from_numpy((prev_lc * self.prev_band_scale)[None, ...])
        sample["x"] = torch.cat([sample["x"], prev_band_input], dim=0)  # [14, H, W]
        # Keep raw previous LC for temporal consistency loss (class-code comparisons).
        sample["prev_lc"] = torch.from_numpy(prev_lc[None, ...])
        if prev_conf is not None:
            sample["prev_conf"] = torch.from_numpy(prev_conf[None, ...])

        # Apply augmentation to ALL tensors (including prev_lc band inside x)
        if orig_augment:
            if _rnd.random() > 0.5:
                sample = {k: v.flip(-1) if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}
            if _rnd.random() > 0.5:
                sample = {k: v.flip(-2) if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}
            k_rot = _rnd.randint(0, 3)
            if k_rot > 0:
                sample = {k: torch.rot90(v, k_rot, [-2, -1])
                          if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}

        # Make all tensors contiguous (fixes "read-only" from flip/rot90 views)
        sample = {k: v.contiguous() if isinstance(v, torch.Tensor) else v
                  for k, v in sample.items()}

        return sample


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(
    model,
    year,
    classes,
    prev_pred_tif,
    device,
    *,
    climate_mean: np.ndarray,
    climate_std: np.ndarray,
    prev_conf_tif: Path | None = None,
    conf_gate: float = CONF_GATING_THRESHOLD,
    teacher_forcing_ratio: float = 0.0,
    modern_influence: float = 1.0,
    modern_band_scale: float = MODERN_BAND_SCALE,
    prev_band_scale: float = PREV_BAND_SCALE,
    rare_model=None,
    rare_class_ids: list[int] | None = None,
    rare_overlay_alpha: float = RARE_OVERLAY_ALPHA,
    rare_overlay_conf: float = RARE_OVERLAY_CONF,
    rare_conf_boost: float = 1.0,
):
    """Tile-based inference → saves predicted + confidence GeoTIFF."""
    out_tif  = predicted_tif_path(year)
    conf_tif = OUT_DIR / f"landcover_LCov{year}_confidence.tif"

    model.eval()
    if rare_model is not None:
        rare_model.eval()

    with rio.open(INPUT_TIF) as src:
        raster_w, raster_h = src.width, src.height
        transform = src.transform
        crs = src.crs

    with rio.open(SEA_MASK_TIF) as S:
        sea_full = S.read(1)
    land_full = sea_full == 0

    pred_map = np.full((raster_h, raster_w), 255, dtype=np.uint8)
    conf_map = np.zeros((raster_h, raster_w), dtype=np.float32)
    score_map = np.full((raster_h, raster_w), -1e9, dtype=np.float32)

    tiles = list(compute_tiles(raster_w, raster_h, tile=PRED_TILE, overlap=PRED_OVERLAP))
    NODATA_INPUT = 214748368
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)

    with (
        rio.open(INPUT_TIF) as X_src,
        rio.open(MODERN_LC_TIF) as M_src,
        rio.open(prev_pred_tif) as P_src,
    ):
        C_src = rio.open(prev_conf_tif) if prev_conf_tif is not None and Path(prev_conf_tif).exists() else None
        with torch.no_grad():
            for ti, win in enumerate(tiles):
                # 12 climate bands
                x = X_src.read(
                    indexes=list(range(1, N_CLIMATE_BANDS + 1)), window=win
                ).astype(np.float32)
                nodata_mask = x == NODATA_INPUT
                x[nodata_mask] = np.nan
                x = normalize_climate_bands(x, climate_mean, climate_std)

                # Modern LC band
                lc = M_src.read(1, window=win).astype(np.float32)
                lc_nodata = M_src.nodata
                if lc_nodata is not None:
                    lc[lc == lc_nodata] = -1.0

                # Prev predicted LC band
                prev_lc = P_src.read(1, window=win).astype(np.float32)
                prev_nodata = P_src.nodata
                if prev_nodata is not None:
                    prev_lc[prev_lc == prev_nodata] = -1.0

                if C_src is not None:
                    prev_conf = C_src.read(1, window=win).astype(np.float32)
                    c_nodata = C_src.nodata
                    if c_nodata is not None:
                        prev_conf[prev_conf == c_nodata] = -1.0
                    low_conf = prev_conf < conf_gate
                    mod_inf = float(np.clip(modern_influence, 0.0, 1.0))
                    modern_blend = ((1.0 - mod_inf) * prev_lc + mod_inf * lc).astype(np.float32)
                    prev_lc = np.where(low_conf, modern_blend, prev_lc)

                tf = float(np.clip(teacher_forcing_ratio, 0.0, 1.0)) * float(np.clip(modern_influence, 0.0, 1.0))
                if tf > 0:
                    prev_lc = ((1.0 - tf) * prev_lc + tf * lc).astype(np.float32)

                # Assemble [14, H, W]
                x = np.concatenate(
                    [x, (lc * modern_band_scale)[None], (prev_lc * prev_band_scale)[None]],
                    axis=0,
                )

                x_t = torch.from_numpy(x).unsqueeze(0).to(device)
                logits = model(x_t)
                probs = F.softmax(logits, dim=1)
                if rare_model is not None and rare_class_ids:
                    rare_probs = F.softmax(rare_model(x_t[:, :N_INPUT_BANDS_SPECIALIST]), dim=1)
                    probs = apply_rare_overlay(
                        probs,
                        rare_probs,
                        rare_class_ids,
                        alpha=rare_overlay_alpha,
                        conf_thresh=rare_overlay_conf,
                    )
                # Klassenspezifische Konfidenz-Schwellen: boost rare probs for argmax
                # decision only; original probs used for confidence TIF.
                if rare_conf_boost > 1.0 and rare_class_ids:
                    boosted = probs.clone()
                    boosted[:, rare_class_ids, :, :] = boosted[:, rare_class_ids, :, :] * rare_conf_boost
                    pred_class = boosted.argmax(1).squeeze(0).cpu().numpy()
                else:
                    pred_class = probs.argmax(1).squeeze(0).cpu().numpy()
                pred_conf = probs.max(1).values.squeeze(0).cpu().numpy()
                pred_lc_arr = class_codes[pred_class]

                # Overlap handling: edge-tapered confidence to reduce visible tile seams.
                row_off = win.row_off
                col_off = win.col_off
                h = int(win.height)
                w = int(win.width)
                r0, c0 = row_off, col_off
                r1, c1 = row_off + h, col_off + w
                blend = tile_edge_weight(h, w, PRED_OVERLAP)
                tile_score = pred_conf * blend

                region_score = score_map[r0:r1, c0:c1]
                update_mask = tile_score > region_score
                pred_map[r0:r1, c0:c1] = np.where(
                    update_mask, pred_lc_arr, pred_map[r0:r1, c0:c1]
                )
                conf_map[r0:r1, c0:c1] = np.where(
                    update_mask, pred_conf, conf_map[r0:r1, c0:c1]
                )
                score_map[r0:r1, c0:c1] = np.where(
                    update_mask, tile_score, region_score
                )

                if (ti + 1) % 500 == 0 or (ti + 1) == len(tiles):
                    print(f"    Inference {ti+1}/{len(tiles)} tiles")

        if C_src is not None:
            C_src.close()

    # Sea → nodata
    pred_map[~land_full] = 255

    # Write GeoTIFF
    out_profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "width": raster_w,
        "height": raster_h,
        "count": 1,
        "crs": crs,
        "transform": transform,
        "nodata": 255,
        "compress": "lzw",
    }
    with rio.open(out_tif, "w", **out_profile) as dst:
        dst.write(pred_map, 1)

    conf_profile = out_profile.copy()
    conf_profile["dtype"] = "float32"
    conf_profile["nodata"] = -1.0
    with rio.open(conf_tif, "w", **conf_profile) as dst:
        conf_out = conf_map.copy()
        conf_out[~land_full] = -1.0
        dst.write(conf_out, 1)

    print(f"  ✓ {out_tif.name}")
    print(f"  ✓ {conf_tif.name}")
    return out_tif


def run_inference_ensemble(
    models,
    year,
    classes,
    prev_pred_tif,
    device,
    *,
    climate_mean: np.ndarray,
    climate_std: np.ndarray,
    **kwargs,
):
    """Average probabilities from multiple models for late-slice stabilization."""
    if len(models) == 1:
        return run_inference(
            models[0],
            year,
            classes,
            prev_pred_tif,
            device,
            climate_mean=climate_mean,
            climate_std=climate_std,
            **kwargs,
        )

    out_tif = predicted_tif_path(year)
    conf_tif = OUT_DIR / f"landcover_LCov{year}_confidence.tif"
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)

    for m in models:
        m.eval()

    with rio.open(INPUT_TIF) as src:
        raster_w, raster_h = src.width, src.height
        transform = src.transform
        crs = src.crs

    with rio.open(SEA_MASK_TIF) as S:
        sea_full = S.read(1)
    land_full = sea_full == 0

    pred_map = np.full((raster_h, raster_w), 255, dtype=np.uint8)
    conf_map = np.zeros((raster_h, raster_w), dtype=np.float32)
    score_map = np.full((raster_h, raster_w), -1e9, dtype=np.float32)

    tiles = list(compute_tiles(raster_w, raster_h, tile=PRED_TILE, overlap=PRED_OVERLAP))
    NODATA_INPUT = 214748368
    prev_conf_tif = kwargs.get("prev_conf_tif")
    conf_gate = kwargs.get("conf_gate", CONF_GATING_THRESHOLD)
    teacher_forcing_ratio = kwargs.get("teacher_forcing_ratio", 0.0)
    modern_influence = kwargs.get("modern_influence", 1.0)
    modern_band_scale = kwargs.get("modern_band_scale", MODERN_BAND_SCALE)
    prev_band_scale = kwargs.get("prev_band_scale", PREV_BAND_SCALE)
    rare_model = kwargs.get("rare_model")
    rare_class_ids = kwargs.get("rare_class_ids")
    rare_overlay_alpha = kwargs.get("rare_overlay_alpha", RARE_OVERLAY_ALPHA)
    rare_overlay_conf = kwargs.get("rare_overlay_conf", RARE_OVERLAY_CONF)
    rare_conf_boost = kwargs.get("rare_conf_boost", 1.0)
    rare_model.eval()

    with rio.open(INPUT_TIF) as X_src, rio.open(MODERN_LC_TIF) as M_src, rio.open(prev_pred_tif) as P_src:
        C_src = rio.open(prev_conf_tif) if prev_conf_tif is not None and Path(prev_conf_tif).exists() else None
        with torch.no_grad():
            for ti, win in enumerate(tiles):
                x = X_src.read(indexes=list(range(1, N_CLIMATE_BANDS + 1)), window=win).astype(np.float32)
                nodata_mask = x == NODATA_INPUT
                x[nodata_mask] = np.nan
                x = normalize_climate_bands(x, climate_mean, climate_std)

                lc = M_src.read(1, window=win).astype(np.float32)
                lc_nodata = M_src.nodata
                if lc_nodata is not None:
                    lc[lc == lc_nodata] = -1.0

                prev_lc = P_src.read(1, window=win).astype(np.float32)
                prev_nodata = P_src.nodata
                if prev_nodata is not None:
                    prev_lc[prev_lc == prev_nodata] = -1.0

                if C_src is not None:
                    prev_conf = C_src.read(1, window=win).astype(np.float32)
                    c_nodata = C_src.nodata
                    if c_nodata is not None:
                        prev_conf[prev_conf == c_nodata] = -1.0
                    mod_inf = float(np.clip(modern_influence, 0.0, 1.0))
                    modern_blend = ((1.0 - mod_inf) * prev_lc + mod_inf * lc).astype(np.float32)
                    prev_lc = np.where(prev_conf < conf_gate, modern_blend, prev_lc)

                tf = float(np.clip(teacher_forcing_ratio, 0.0, 1.0)) * float(np.clip(modern_influence, 0.0, 1.0))
                if tf > 0:
                    prev_lc = ((1.0 - tf) * prev_lc + tf * lc).astype(np.float32)

                x = np.concatenate(
                    [x, (lc * modern_band_scale)[None], (prev_lc * prev_band_scale)[None]],
                    axis=0,
                )
                x_t = torch.from_numpy(x).unsqueeze(0).to(device)

                probs_all = []
                for m in models:
                    logits = m(x_t)
                    probs_all.append(F.softmax(logits, dim=1))
                probs = torch.stack(probs_all, dim=0).mean(dim=0)
                if rare_model is not None and rare_class_ids:
                    rare_probs = F.softmax(rare_model(x_t[:, :N_INPUT_BANDS_SPECIALIST]), dim=1)
                    probs = apply_rare_overlay(
                        probs,
                        rare_probs,
                        rare_class_ids,
                        alpha=rare_overlay_alpha,
                        conf_thresh=rare_overlay_conf,
                    )

                if rare_conf_boost > 1.0 and rare_class_ids:
                    boosted = probs.clone()
                    boosted[:, rare_class_ids, :, :] = boosted[:, rare_class_ids, :, :] * rare_conf_boost
                    pred_class = boosted.argmax(1).squeeze(0).cpu().numpy()
                else:
                    pred_class = probs.argmax(1).squeeze(0).cpu().numpy()
                pred_conf = probs.max(1).values.squeeze(0).cpu().numpy()
                pred_lc_arr = class_codes[pred_class]

                row_off = win.row_off
                col_off = win.col_off
                h = int(win.height)
                w = int(win.width)
                r0, c0 = row_off, col_off
                r1, c1 = row_off + h, col_off + w
                blend = tile_edge_weight(h, w, PRED_OVERLAP)
                tile_score = pred_conf * blend

                region_score = score_map[r0:r1, c0:c1]
                update_mask = tile_score > region_score
                pred_map[r0:r1, c0:c1] = np.where(update_mask, pred_lc_arr, pred_map[r0:r1, c0:c1])
                conf_map[r0:r1, c0:c1] = np.where(update_mask, pred_conf, conf_map[r0:r1, c0:c1])
                score_map[r0:r1, c0:c1] = np.where(update_mask, tile_score, region_score)

                if (ti + 1) % 500 == 0 or (ti + 1) == len(tiles):
                    print(f"    Ensemble inference {ti+1}/{len(tiles)} tiles")

        if C_src is not None:
            C_src.close()

    pred_map[~land_full] = 255
    out_profile = {
        "driver": "GTiff",
        "dtype": "uint8",
        "width": raster_w,
        "height": raster_h,
        "count": 1,
        "crs": crs,
        "transform": transform,
        "nodata": 255,
        "compress": "lzw",
    }
    with rio.open(out_tif, "w", **out_profile) as dst:
        dst.write(pred_map, 1)
    conf_profile = out_profile.copy()
    conf_profile["dtype"] = "float32"
    conf_profile["nodata"] = -1.0
    with rio.open(conf_tif, "w", **conf_profile) as dst:
        conf_out = conf_map.copy()
        conf_out[~land_full] = -1.0
        dst.write(conf_out, 1)

    print(f"  ✓ {out_tif.name}")
    print(f"  ✓ {conf_tif.name}")
    return out_tif


# ─────────────────────────────────────────────────────────────────────────────
# Train one timeslice
# ─────────────────────────────────────────────────────────────────────────────

def train_one_slice(
    year: int,
    chain: list[int],
    dist_df,
    device,
    *,
    max_steps: int = MAX_STEPS,
    num_workers: int = 2,
    warm_start: bool = WARM_START,
    base_lr: float = LR,
    lr_decay_start_year: int = LATE_LR_DECAY_START_YEAR,
    lr_decay_gamma: float = LATE_LR_DECAY_GAMMA,
    lr_decay_interval: int = LATE_LR_DECAY_INTERVAL,
    class_weight_ema: float = CLASS_WEIGHT_EMA,
    class_weight_power: float = 1.0,
    class_weight_min: float = 0.5,
    class_weight_max: float = 25.0,
    prev_class_weights: np.ndarray | None = None,
    rare_oversample: bool = False,
    rare_freq_thresh: float = 0.03,
    rare_oversample_strength: float = 2.0,
    rare_sampler_max_weight: float = 8.0,
    use_distance_loss: bool = False,
    min_valid_pixels: int = MIN_VALID_PIXELS,
    min_valid_scale_steps: float = MIN_VALID_SCALE_STEPS,
    lambda_temporal: float = LAMBDA_TEMPORAL,
    temporal_conf_thresh: float = TEMPORAL_CONF_THRESH,
    conf_gate: float = CONF_GATING_THRESHOLD,
    tf_start: float = TEACHER_FORCING_START,
    tf_end: float = TEACHER_FORCING_END,
    modern_decay_start_year: int = MODERN_DECAY_START_YEAR,
    modern_decay_end_year: int = MODERN_DECAY_END_YEAR,
    modern_influence_min: float = MODERN_INFLUENCE_MIN,
    modern_band_scale: float = MODERN_BAND_SCALE,
    prev_band_scale: float = PREV_BAND_SCALE,
    use_rare_specialist: bool = USE_RARE_SPECIALIST,
    rare_specialist_steps_frac: float = RARE_SPECIALIST_STEPS_FRAC,
    rare_specialist_boost: float = RARE_SPECIALIST_BOOST,
    rare_nonrare_weight: float = RARE_NONRARE_WEIGHT,
    rare_specialist_lr_scale: float = RARE_SPECIALIST_LR_SCALE,
    rare_overlay_alpha: float = RARE_OVERLAY_ALPHA,
    rare_overlay_conf: float = RARE_OVERLAY_CONF,
    ensemble_start_year: int = LATE_ENSEMBLE_START_YEAR,
    ensemble_seeds: int = LATE_ENSEMBLE_SEEDS,
    focal_gamma: float = FOCAL_GAMMA,
    use_hard_neg_mining: bool = USE_HARD_NEG_MINING,
    hnm_strength: float = HNM_STRENGTH,
    rare_conf_boost: float = RARE_CONF_BOOST,
    rare_centered_windows: bool = False,
    rare_centered_max_per_class: int = 60,
):
    """Train + infer a single timeslice.  Returns a result dict."""
    t0 = time.time()

    # Previous prediction
    prev_pred_tif = get_previous_prediction_tif(year, chain)
    prev_conf_tif = get_previous_confidence_tif(year, chain)
    print(f"  Prev Prediction: {Path(prev_pred_tif).name}")
    if prev_conf_tif is not None:
        print(f"  Prev Confidence: {Path(prev_conf_tif).name}")

    # Classes & distance matrix for this slice
    label_tif = paleo_label_tif(year)
    band_csv = paleo_band_csv(year)
    classes = load_band_mapping(str(band_csv))
    distance = build_aligned_distance(dist_df, classes, normalize=True)
    distance_t = torch.tensor(distance.values, dtype=torch.float32, device=device)
    print(f"  Klassen: {len(classes)} → {classes}")

    # Global climate stats for seam-free tile normalization.
    climate_mean, climate_std = compute_or_load_climate_stats()
    modern_influence = modern_influence_for_year(
        year,
        start_year=modern_decay_start_year,
        end_year=modern_decay_end_year,
        min_influence=modern_influence_min,
    )
    print(
        f"  Modern influence: {modern_influence:.2f} "
        f"(start={modern_decay_start_year}, end={modern_decay_end_year}, min={modern_influence_min:.2f})"
    )

    # DataLoader
    dataset = PaleoTilesChain(
        prev_pred_tif=prev_pred_tif,
        prev_conf_tif=prev_conf_tif,
        conf_gate=conf_gate,
        teacher_forcing_ratio=tf_start,
        modern_influence=modern_influence,
        modern_band_scale=modern_band_scale,
        prev_band_scale=prev_band_scale,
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
        climate_mean=climate_mean,
        climate_std=climate_std,
        augment=AUGMENT,
    )
    val_size = int(len(dataset) * 0.1)
    train_ds, val_ds = random_split(dataset, [len(dataset) - val_size, val_size])
    print(f"  Tiles: {len(dataset)}  (Train: {len(train_ds)}, Val: {len(val_ds)})")

    # Class weights
    print("  Class Weights berechnen...")
    cw, freq, class_px, total_px = compute_class_weights(dataset, classes)
    cw = shape_class_weights(
        cw,
        power=class_weight_power,
        min_w=class_weight_min,
        max_w=class_weight_max,
    )
    if (
        class_weight_ema > 0
        and prev_class_weights is not None
        and len(prev_class_weights) == len(cw)
    ):
        cw = class_weight_ema * prev_class_weights + (1.0 - class_weight_ema) * cw
        cw = cw / (np.mean(cw) + 1e-8)
        cw = shape_class_weights(
            cw,
            power=1.0,
            min_w=class_weight_min,
            max_w=class_weight_max,
        )
        print(f"  Class weights EMA smoothing aktiviert (alpha={class_weight_ema:.2f})")

    train_sampler = None
    rare_mask = freq < float(rare_freq_thresh)
    if rare_oversample:
        train_sampler = make_rare_sampler(
            dataset,
            train_ds.indices,
            rare_mask,
            strength=rare_oversample_strength,
            min_weight=1.0,
            max_weight=rare_sampler_max_weight,
        )
        print(
            f"  Rare oversampling: classes<{rare_freq_thresh:.3f} => {int(rare_mask.sum())} rare classes"
        )
        if train_sampler is None:
            print("  Rare oversampling: keine seltenen Tile-Signale gefunden, fallback auf shuffle")

    # Patch-Resampling: add tiles centered on rare-class pixels (complementary to sampler)
    if rare_centered_windows and rare_mask.any():
        rare_codes = [int(c) for c, is_rare in zip(classes, rare_mask) if is_rare]
        n_added = add_rare_centered_windows(
            dataset, label_tif, rare_codes, TILE_SIZE,
            max_extra_per_class=rare_centered_max_per_class,
        )
        print(f"  Rare centered windows: {n_added} extra Tiles hinzugefügt ({len(rare_codes)} seltene Klassen)")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=num_workers
    )

    effective_steps = max_steps
    if total_px < min_valid_pixels:
        effective_steps = max(200, int(max_steps * min_valid_scale_steps))
        print(
            f"  ⚠ Wenige gültige Label-Pixel ({total_px:,} < {min_valid_pixels:,}) → "
            f"reduziere Steps auf {effective_steps}"
        )

    cw_tensor = torch.tensor(cw, dtype=torch.float32)
    top5 = np.argsort(cw)[-5:][::-1]
    for ci in top5:
        print(f"    {classes[ci]:>3s}: w={cw[ci]:.2f}  ({100*freq[ci]:.2f}%)")

    # Model (+ optional warm-start)
    lr_now = lr_for_year(base_lr, year, lr_decay_start_year, lr_decay_gamma, lr_decay_interval)
    print(f"  LR für Slice {year}: {lr_now:.2e}")

    model = UNet(in_ch=N_INPUT_BANDS_CHAIN, classes=len(classes), base=64).to(device)
    if warm_start:
        idx = chain.index(year)
        if idx > 0:
            prev_year = chain[idx - 1]
            prev_ckpt = checkpoint_path(prev_year)
            if prev_ckpt.exists():
                try:
                    ckpt = torch.load(prev_ckpt, map_location=device, weights_only=False)
                    model.load_state_dict(ckpt["model_state_dict"], strict=True)
                    print(f"  ✓ Warm-start von {prev_ckpt.name}")
                except Exception as e:
                    print(f"  ⚠ Warm-start fehlgeschlagen ({e}); starte fresh")

    criterion = PaleoCompositeLoss(
        lambdas=LAMBDAS,
        gamma=focal_gamma,
        class_weights=cw_tensor,
        D=(distance_t if use_distance_loss else None),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_now, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Modell: {n_params:,} Parameter")

    # Training loop
    model.train()
    losses_hist: list[float] = []
    accs_hist: list[float] = []
    bal_accs_hist: list[float] = []
    maj_base_hist: list[float] = []
    kappa_hist: list[float] = []
    best_loss = float("inf")
    step = 0
    epoch = 0

    n_cls = len(classes)

    while step < effective_steps:
        epoch += 1

        # Scheduled teacher forcing (linear decay over epochs)
        progress = step / max(1, effective_steps)
        tf_now = tf_start + (tf_end - tf_start) * progress
        dataset.teacher_forcing_ratio = float(np.clip(tf_now, 0.0, 1.0))

        epoch_cm = np.zeros((n_cls, n_cls), dtype=np.int64)  # accumulate over epoch

        for batch in train_loader:
            if step >= effective_steps:
                break
            x = batch["x"].to(device)
            y = batch["y_soft"].to(device)
            mask = batch["mask"].to(device)
            if mask.sum() < 10:
                continue

            optimizer.zero_grad()
            logits = model(x)

            # Hard Negative Mining: upweight misclassified rare-class pixels
            pixel_weight = None
            if use_hard_neg_mining and rare_mask.any():
                with torch.no_grad():
                    pred_det = logits.detach().argmax(1)          # [B,H,W]
                    tgt_det  = y.detach().argmax(1)               # [B,H,W]
                    wrong    = (pred_det != tgt_det) & mask.bool()
                    # Build per-class rare flag tensor on device
                    rare_t = torch.as_tensor(rare_mask, device=device, dtype=torch.bool)
                    is_rare_pixel = rare_t[tgt_det]               # [B,H,W]
                    pixel_weight = torch.ones_like(mask, dtype=torch.float32)
                    pixel_weight[wrong & is_rare_pixel] = float(hnm_strength)

            alpha = batch["alpha"].to(device) if "alpha" in batch else None
            loss = criterion(logits, y, mask, weight=pixel_weight, alpha=alpha)

            # Temporal consistency loss: penalize unnecessary drift from prev_lc.
            if lambda_temporal > 0 and "prev_lc" in batch:
                prev_lc = batch["prev_lc"].to(device).squeeze(1)
                pred_idx = logits.argmax(1)
                valid_prev = (prev_lc >= 0)
                if "prev_conf" in batch:
                    prev_conf = batch["prev_conf"].to(device).squeeze(1)
                    valid_prev = valid_prev & (prev_conf >= temporal_conf_thresh)
                temporal_mask = valid_prev & mask.bool()
                if temporal_mask.any():
                    temporal_term = (pred_idx != prev_lc.long()).float()
                    temporal_loss = temporal_term[temporal_mask].mean()
                    loss = loss + lambda_temporal * temporal_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                pred = logits.argmax(1)
                tgt = y.argmax(1)
                valid = mask.bool()
                acc = (((pred == tgt) & valid).float().sum() / valid.sum().clamp(min=1)).item()

                pred_v = pred[valid]
                tgt_v = tgt[valid]
                if tgt_v.numel() > 0:
                    n_cls = len(classes)
                    enc = (tgt_v.long() * n_cls + pred_v.long()).reshape(-1)
                    cm = torch.bincount(enc, minlength=n_cls * n_cls).reshape(n_cls, n_cls).float()
                    epoch_cm += cm.cpu().numpy().astype(np.int64)
                    rec = cm.diag() / cm.sum(1).clamp(min=1)
                    present = cm.sum(1) > 0
                    bal_acc = rec[present].mean().item() if present.any() else float("nan")

                    tgt_counts = torch.bincount(tgt_v.long(), minlength=n_cls).float()
                    maj_base = (tgt_counts.max() / tgt_counts.sum().clamp(min=1)).item()

                    n = cm.sum().clamp(min=1)
                    po = (cm.diag().sum() / n).item()
                    row = cm.sum(1)
                    col = cm.sum(0)
                    pe = ((row * col).sum() / (n * n)).item()
                    if (1.0 - pe) > 1e-8:
                        kappa = (po - pe) / (1.0 - pe)
                    else:
                        kappa = float("nan")
                else:
                    bal_acc = float("nan")
                    maj_base = float("nan")
                    kappa = float("nan")

            losses_hist.append(loss.item())
            accs_hist.append(acc)
            bal_accs_hist.append(bal_acc)
            maj_base_hist.append(maj_base)
            kappa_hist.append(kappa)
            step += 1

            if step % LOG_EVERY == 0:
                avg_loss = np.mean(losses_hist[-LOG_EVERY:])
                avg_acc = np.mean(accs_hist[-LOG_EVERY:])
                avg_bal_acc = np.nanmean(bal_accs_hist[-LOG_EVERY:])
                avg_maj_base = np.nanmean(maj_base_hist[-LOG_EVERY:])
                avg_kappa = np.nanmean(kappa_hist[-LOG_EVERY:])
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"    Step {step:4d}/{effective_steps}"
                    f"  loss={avg_loss:.4f}  acc={avg_acc:.3f}"
                    f"  bal_acc={avg_bal_acc:.3f}  maj_base={avg_maj_base:.3f}"
                    f"  kappa={avg_kappa:.3f}"
                    f"  lr={lr_now:.2e}"
                    f"  tf={dataset.teacher_forcing_ratio:.2f}"
                )
                if avg_loss < best_loss:
                    best_loss = avg_loss

        # ── Epoch Confusion Matrix ────────────────────────────────────────────
        row_sums = epoch_cm.sum(axis=1)          # true counts per class
        col_sums = epoch_cm.sum(axis=0)          # predicted counts per class
        total = epoch_cm.sum()
        if total > 0:
            ep_acc     = epoch_cm.diagonal().sum() / total
            rec_per    = np.where(row_sums > 0, epoch_cm.diagonal() / row_sums, np.nan)
            prec_per   = np.where(col_sums > 0, epoch_cm.diagonal() / col_sums, np.nan)
            f1_per     = np.where(
                (rec_per + prec_per) > 0,
                2 * rec_per * prec_per / (rec_per + prec_per + 1e-8),
                np.nan,
            )
            ep_bal_acc = np.nanmean(rec_per)
            print(f"  ── Epoche {epoch}  steps={step}/{effective_steps}"
                  f"  acc={ep_acc:.3f}  bal_acc={ep_bal_acc:.3f} ──")
            # Header
            print(f"    {'Cls':>4s}  {'n_true':>7s}  {'Recall':>7s}  {'Precis':>7s}  {'F1':>6s}")
            for ci, code in enumerate(classes):
                if row_sums[ci] == 0 and col_sums[ci] == 0:
                    continue   # class absent in this epoch — skip
                marker = "*" if (not np.isnan(rec_per[ci]) and rec_per[ci] < 0.20) else " "
                print(
                    f"    {code:>4s}{marker} {int(row_sums[ci]):>7d}"
                    f"  {rec_per[ci]:>7.3f}  {prec_per[ci]:>7.3f}  {f1_per[ci]:>6.3f}"
                )
            print()   # blank line after table

    train_time = time.time() - t0
    final_loss = np.mean(losses_hist[-LOG_EVERY:]) if losses_hist else float("nan")
    final_acc = np.mean(accs_hist[-LOG_EVERY:]) if accs_hist else float("nan")
    final_bal_acc = np.nanmean(bal_accs_hist[-LOG_EVERY:]) if bal_accs_hist else float("nan")
    final_maj_base = np.nanmean(maj_base_hist[-LOG_EVERY:]) if maj_base_hist else float("nan")
    final_kappa = np.nanmean(kappa_hist[-LOG_EVERY:]) if kappa_hist else float("nan")
    print(f"  Training fertig: {step} steps, {epoch} epochs in {train_time:.0f}s")
    print(
        f"  Final: loss={final_loss:.4f}, acc={final_acc:.3f},"
        f" bal_acc={final_bal_acc:.3f}, maj_base={final_maj_base:.3f},"
        f" kappa={final_kappa:.3f}"
    )

    rare_model = None
    rare_class_ids = np.where(rare_mask)[0].astype(int).tolist()
    rare_steps = 0
    if use_rare_specialist and len(rare_class_ids) > 0:
        rare_steps = max(100, int(effective_steps * float(np.clip(rare_specialist_steps_frac, 0.05, 2.0))))
        print(
            f"  Rare specialist: trainiere zweites UNet für {len(rare_class_ids)} rare Klassen "
            f"({rare_steps} steps)"
        )

        rare_sampler = make_rare_sampler(
            dataset,
            train_ds.indices,
            rare_mask,
            strength=max(1.0, rare_oversample_strength),
            min_weight=1.0,
            max_weight=rare_sampler_max_weight,
        )
        rare_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=(rare_sampler is None),
            sampler=rare_sampler,
            num_workers=num_workers,
        )

        # Specialist uses 13 bands (climate + modern LC), no prev-LC chain input,
        # so it learns the climate-niche signal directly without wrong temporal context.
        rare_model = _init_specialist_from_main(
            model, n_bands=N_INPUT_BANDS_SPECIALIST, n_classes=len(classes), device=device
        )

        rare_cw = cw.astype(np.float32).copy()
        rare_cw *= float(np.clip(rare_nonrare_weight, 0.0, 1.5))
        rare_cw[np.asarray(rare_class_ids, dtype=int)] = (
            cw[np.asarray(rare_class_ids, dtype=int)] * float(max(1.0, rare_specialist_boost))
        )
        rare_cw = np.clip(rare_cw, 0.05, class_weight_max * 2.0)
        rare_cw = rare_cw / (rare_cw.mean() + 1e-8)
        rare_cw_t = torch.tensor(rare_cw, dtype=torch.float32)

        criterion_rare = PaleoCompositeLoss(
            lambdas=LAMBDAS,
            class_weights=rare_cw_t,
            D=(distance_t if use_distance_loss else None),
        ).to(device)
        rare_lr_now = float(lr_now) * float(np.clip(rare_specialist_lr_scale, 0.05, 2.0))
        opt_rare = torch.optim.AdamW(rare_model.parameters(), lr=rare_lr_now, weight_decay=1e-4)
        print(f"  Rare LR: {rare_lr_now:.2e} (scale={rare_specialist_lr_scale:.2f})")

        rare_model.train()
        rs = 0
        rare_losses_hist: list[float] = []
        rare_accs_hist: list[float] = []
        rare_bal_accs_hist: list[float] = []
        rare_kappa_hist: list[float] = []
        best_rare_loss = float("inf")
        best_rare_state = {k: v.detach().cpu().clone() for k, v in rare_model.state_dict().items()}
        while rs < rare_steps:
            progress_rare = rs / max(1, rare_steps)
            dataset.teacher_forcing_ratio = float(np.clip(tf_start + (tf_end - tf_start) * progress_rare, 0.0, 1.0))
            for batch in rare_loader:
                if rs >= rare_steps:
                    break
                x = batch["x"].to(device)
                y = batch["y_soft"].to(device)
                mask = batch["mask"].to(device)
                if mask.sum() < 10:
                    continue

                opt_rare.zero_grad()
                logits = rare_model(x[:, :N_INPUT_BANDS_SPECIALIST])
                loss_r = criterion_rare(logits, y, mask)

                if lambda_temporal > 0 and "prev_lc" in batch:
                    prev_lc = batch["prev_lc"].to(device).squeeze(1)
                    pred_idx = logits.argmax(1)
                    valid_prev = (prev_lc >= 0)
                    if "prev_conf" in batch:
                        prev_conf = batch["prev_conf"].to(device).squeeze(1)
                        valid_prev = valid_prev & (prev_conf >= temporal_conf_thresh)
                    temporal_mask = valid_prev & mask.bool()
                    if temporal_mask.any():
                        temporal_term = (pred_idx != prev_lc.long()).float()
                        temporal_loss = temporal_term[temporal_mask].mean()
                        loss_r = loss_r + lambda_temporal * temporal_loss

                loss_r.backward()
                torch.nn.utils.clip_grad_norm_(rare_model.parameters(), 1.0)
                opt_rare.step()
                rare_losses_hist.append(float(loss_r.item()))

                with torch.no_grad():
                    pred_r = logits.argmax(1)
                    tgt_r = y.argmax(1)
                    valid_r = mask.bool()
                    acc_r = (((pred_r == tgt_r) & valid_r).float().sum() / valid_r.sum().clamp(min=1)).item()
                    rare_accs_hist.append(acc_r)
                    pred_rv = pred_r[valid_r]
                    tgt_rv = tgt_r[valid_r]
                    if tgt_rv.numel() > 0:
                        n_cls = len(classes)
                        enc_r = (tgt_rv.long() * n_cls + pred_rv.long()).reshape(-1)
                        cm_r = torch.bincount(enc_r, minlength=n_cls * n_cls).reshape(n_cls, n_cls).float()
                        rec_r = cm_r.diag() / cm_r.sum(1).clamp(min=1)
                        present_r = cm_r.sum(1) > 0
                        bal_acc_r = rec_r[present_r].mean().item() if present_r.any() else float("nan")
                        n_r = cm_r.sum().clamp(min=1)
                        po_r = (cm_r.diag().sum() / n_r).item()
                        pe_r = ((cm_r.sum(1) * cm_r.sum(0)).sum() / (n_r * n_r)).item()
                        kappa_r = (po_r - pe_r) / (1.0 - pe_r) if (1.0 - pe_r) > 1e-8 else float("nan")
                    else:
                        bal_acc_r = float("nan")
                        kappa_r = float("nan")
                    rare_bal_accs_hist.append(bal_acc_r)
                    rare_kappa_hist.append(kappa_r)

                rs += 1

                if rs % LOG_EVERY == 0 or rs == rare_steps:
                    avg_rare_loss = float(np.mean(rare_losses_hist[-LOG_EVERY:]))
                    avg_rare_acc = float(np.mean(rare_accs_hist[-LOG_EVERY:]))
                    avg_rare_bal = float(np.nanmean(rare_bal_accs_hist[-LOG_EVERY:]))
                    avg_rare_kappa = float(np.nanmean(rare_kappa_hist[-LOG_EVERY:]))
                    print(
                        f"    Rare Step {rs:4d}/{rare_steps}"
                        f"  loss={avg_rare_loss:.4f}"
                        f"  acc={avg_rare_acc:.3f}"
                        f"  bal_acc={avg_rare_bal:.3f}"
                        f"  kappa={avg_rare_kappa:.3f}"
                    )
                    if avg_rare_loss < best_rare_loss:
                        best_rare_loss = avg_rare_loss
                        best_rare_state = {
                            k: v.detach().cpu().clone() for k, v in rare_model.state_dict().items()
                        }

        if best_rare_state:
            rare_model.load_state_dict(best_rare_state, strict=True)
        final_rare_loss = float(np.mean(rare_losses_hist[-LOG_EVERY:])) if rare_losses_hist else float("nan")
        final_rare_acc = float(np.mean(rare_accs_hist[-LOG_EVERY:])) if rare_accs_hist else float("nan")
        final_rare_bal = float(np.nanmean(rare_bal_accs_hist[-LOG_EVERY:])) if rare_bal_accs_hist else float("nan")
        final_rare_kappa = float(np.nanmean(rare_kappa_hist[-LOG_EVERY:])) if rare_kappa_hist else float("nan")
        print(
            f"  Rare Final: loss={final_rare_loss:.4f}  acc={final_rare_acc:.3f}"
            f"  bal_acc={final_rare_bal:.3f}  kappa={final_rare_kappa:.3f}"
            f"  (best window loss={best_rare_loss:.4f}, weights restored)"
        )

        rare_ckpt_file = checkpoint_rare_path(year)
        torch.save(
            {
                "model_state_dict": rare_model.state_dict(),
                "rare_class_ids": rare_class_ids,
                "rare_overlay_alpha": float(rare_overlay_alpha),
                "rare_overlay_conf": float(rare_overlay_conf),
                "rare_steps": rs,
            },
            rare_ckpt_file,
        )
        print(f"  💾 Rare-Checkpoint: {rare_ckpt_file.name}")
    elif use_rare_specialist:
        print("  Rare specialist: keine rare Klassen nach Schwelle gefunden, überspringe")

    # Save checkpoint
    ckpt_file = checkpoint_path(year)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "step": step,
            "epoch": epoch,
            "train_loss": losses_hist,
            "train_acc": accs_hist,
            "train_bal_acc": bal_accs_hist,
            "train_majority_baseline": maj_base_hist,
            "train_kappa": kappa_hist,
            "config": {
                "timeslice": year,
                "n_input_bands": N_INPUT_BANDS_CHAIN,
                "batch_size": BATCH_SIZE,
                "lr": lr_now,
                "lambdas": LAMBDAS,
                "classes": classes,
                "n_classes": len(classes),
                "prev_pred_tif": str(prev_pred_tif),
                "class_weights": cw.tolist(),
                "effective_steps": effective_steps,
                "teacher_forcing_start": tf_start,
                "teacher_forcing_end": tf_end,
                "confidence_gate": conf_gate,
                "modern_influence": modern_influence,
                "modern_band_scale": modern_band_scale,
                "prev_band_scale": prev_band_scale,
                "class_weight_power": class_weight_power,
                "class_weight_min": class_weight_min,
                "class_weight_max": class_weight_max,
                "rare_oversample": rare_oversample,
                "rare_freq_thresh": rare_freq_thresh,
                "rare_oversample_strength": rare_oversample_strength,
                "rare_sampler_max_weight": rare_sampler_max_weight,
                "use_distance_loss": use_distance_loss,
                "use_rare_specialist": use_rare_specialist,
                "rare_specialist_steps_frac": rare_specialist_steps_frac,
                "rare_specialist_boost": rare_specialist_boost,
                "rare_nonrare_weight": rare_nonrare_weight,
                "rare_specialist_lr_scale": rare_specialist_lr_scale,
                "rare_overlay_alpha": rare_overlay_alpha,
                "rare_overlay_conf": rare_overlay_conf,
                "rare_class_ids": rare_class_ids,
            },
        },
        ckpt_file,
    )
    print(f"  💾 Checkpoint: {ckpt_file.name}")

    # Inference
    print("  Inference...")
    t_inf = time.time()
    models_for_infer = [model]

    # Optional late-slice multi-seed ensemble
    if year >= ensemble_start_year and ensemble_seeds > 1:
        print(f"  Late-slice ensemble aktiviert: {ensemble_seeds} seeds")
        for seed in range(1, ensemble_seeds):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            m_seed = UNet(in_ch=N_INPUT_BANDS_CHAIN, classes=len(classes), base=64).to(device)
            if warm_start and chain.index(year) > 0:
                prev_year = chain[chain.index(year) - 1]
                prev_ckpt = checkpoint_path(prev_year)
                if prev_ckpt.exists():
                    try:
                        ckpt_prev = torch.load(prev_ckpt, map_location=device, weights_only=False)
                        m_seed.load_state_dict(ckpt_prev["model_state_dict"], strict=True)
                    except Exception:
                        pass

            criterion_seed = PaleoCompositeLoss(
                lambdas=LAMBDAS,
                class_weights=cw_tensor,
                D=(distance_t if use_distance_loss else None),
            ).to(device)
            opt_seed = torch.optim.AdamW(m_seed.parameters(), lr=lr_now, weight_decay=1e-4)
            sch_seed = CosineAnnealingLR(opt_seed, T_max=max(200, int(0.5 * effective_steps)), eta_min=1e-5)

            m_seed.train()
            seed_steps = 0
            while seed_steps < max(200, int(0.5 * effective_steps)):
                for batch in train_loader:
                    if seed_steps >= max(200, int(0.5 * effective_steps)):
                        break
                    x = batch["x"].to(device)
                    y = batch["y_soft"].to(device)
                    mask = batch["mask"].to(device)
                    if mask.sum() < 10:
                        continue
                    opt_seed.zero_grad()
                    logits = m_seed(x)
                    loss = criterion_seed(logits, y, mask)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m_seed.parameters(), 1.0)
                    opt_seed.step()
                    sch_seed.step()
                    seed_steps += 1

            seed_ckpt = checkpoint_seed_path(year, seed)
            torch.save({"model_state_dict": m_seed.state_dict(), "seed": seed}, seed_ckpt)
            print(f"    ✓ Seed-{seed} trainiert ({seed_steps} steps), ckpt={seed_ckpt.name}")
            models_for_infer.append(m_seed)

    out = run_inference_ensemble(
        models_for_infer,
        year,
        classes,
        prev_pred_tif,
        device,
        climate_mean=climate_mean,
        climate_std=climate_std,
        prev_conf_tif=prev_conf_tif,
        conf_gate=conf_gate,
        teacher_forcing_ratio=tf_end,
        modern_influence=modern_influence,
        modern_band_scale=modern_band_scale,
        prev_band_scale=prev_band_scale,
        rare_model=rare_model,
        rare_class_ids=rare_class_ids,
        rare_overlay_alpha=rare_overlay_alpha,
        rare_overlay_conf=rare_overlay_conf,
        rare_conf_boost=rare_conf_boost,
    )
    print(f"  Inference fertig in {time.time() - t_inf:.0f}s")

    result = {
        "status": "done",
        "pred_tif": str(out),
        "final_loss": float(final_loss),
        "final_acc": float(final_acc),
        "train_time": train_time,
        "steps": step,
        "epochs": epoch,
        "class_weights": cw.tolist(),
        "rare_class_ids": rare_class_ids,
        "rare_steps": int(rare_steps),
    }

    # Cleanup GPU
    del model, criterion, optimizer
    if "models_for_infer" in locals():
        for m in models_for_infer[1:]:
            del m
    if rare_model is not None:
        del rare_model
    del dataset, train_ds, val_ds, train_loader, val_loader
    torch.cuda.empty_cache()
    gc.collect()

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Sequential timeslice training (chain of UNets)"
    )
    p.add_argument(
        "--steps", type=int, default=MAX_STEPS,
        help=f"Training steps per timeslice (default {MAX_STEPS})"
    )
    p.add_argument(
        "--workers", "-j", type=int, default=2,
        help="DataLoader num_workers (default 2)"
    )
    p.add_argument(
        "--no-skip", action="store_true",
        help="Re-train all slices even if prediction + checkpoint exist"
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Override output directory for predictions/checkpoints (default: config OUT_DIR)"
    )
    p.add_argument(
        "--slices", type=int, nargs="+", default=None,
        help="Only train these specific timeslice years (e.g. --slices 1000 1500 2000)"
    )
    p.add_argument(
        "--slice-range", type=int, nargs=2, metavar=("START", "END"), default=None,
        help="Train all available slices in inclusive range (e.g. --slice-range 10000 16000)"
    )
    p.add_argument(
        "--force-slices", type=int, nargs="+", default=None,
        help="Force re-run for these slices even if prediction+checkpoint already exist"
    )
    p.add_argument("--no-warm-start", action="store_true", help="Disable loading previous-slice checkpoint weights")
    p.add_argument("--late-lr-start", type=int, default=LATE_LR_DECAY_START_YEAR, help="Start year for LR decay")
    p.add_argument("--late-lr-gamma", type=float, default=LATE_LR_DECAY_GAMMA, help="Multiplicative LR decay factor per interval")
    p.add_argument("--late-lr-interval", type=int, default=LATE_LR_DECAY_INTERVAL, help="Years per LR decay step")
    p.add_argument("--conf-gate", type=float, default=CONF_GATING_THRESHOLD, help="Confidence threshold for prev-pred gating")
    p.add_argument("--class-weight-ema", type=float, default=CLASS_WEIGHT_EMA, help="EMA alpha for class-weight smoothing")
    p.add_argument("--class-weight-power", type=float, default=1.0, help="Exponent for class-weight shaping (>1 boosts rare classes)")
    p.add_argument("--class-weight-min", type=float, default=0.5, help="Minimum class weight after shaping")
    p.add_argument("--class-weight-max", type=float, default=25.0, help="Maximum class weight after shaping")
    p.add_argument("--rare-oversample", action="store_true", help="Oversample train tiles containing rare classes")
    p.add_argument("--rare-freq-thresh", type=float, default=0.03, help="Classes with freq below this are treated as rare")
    p.add_argument("--rare-oversample-strength", type=float, default=2.0, help="Strength of rare-tile oversampling")
    p.add_argument("--rare-sampler-max-weight", type=float, default=8.0, help="Max per-tile sampling weight for rare oversampling")
    p.add_argument("--use-distance-loss", action="store_true", help="Enable ecological distance loss term (lambda_dist)")
    p.add_argument("--min-valid-pixels", type=int, default=MIN_VALID_PIXELS, help="If fewer valid pixels, reduce steps")
    p.add_argument("--min-valid-scale", type=float, default=MIN_VALID_SCALE_STEPS, help="Scale factor for steps on sparse slices")
    p.add_argument("--lambda-temporal", type=float, default=LAMBDA_TEMPORAL, help="Temporal consistency loss weight")
    p.add_argument("--temporal-conf-thresh", type=float, default=TEMPORAL_CONF_THRESH, help="Use prev confidence >= threshold in temporal term")
    p.add_argument("--tf-start", type=float, default=TEACHER_FORCING_START, help="Teacher forcing ratio at training start")
    p.add_argument("--tf-end", type=float, default=TEACHER_FORCING_END, help="Teacher forcing ratio at training end")
    p.add_argument("--modern-decay-start", type=int, default=MODERN_DECAY_START_YEAR, help="Year from which modern influence starts decaying")
    p.add_argument("--modern-decay-end", type=int, default=MODERN_DECAY_END_YEAR, help="Year where minimum modern influence is reached")
    p.add_argument("--modern-influence-min", type=float, default=MODERN_INFLUENCE_MIN, help="Minimum modern influence for oldest slices")
    p.add_argument("--modern-band-scale", type=float, default=MODERN_BAND_SCALE, help="Scale factor for modern LC input band")
    p.add_argument("--prev-band-scale", type=float, default=PREV_BAND_SCALE, help="Scale factor for previous-prediction input band")
    p.add_argument("--rare-specialist", action="store_true", help="Train a second UNet specialized on rare classes")
    p.add_argument("--rare-specialist-steps-frac", type=float, default=RARE_SPECIALIST_STEPS_FRAC, help="Rare specialist steps as fraction of main steps")
    p.add_argument("--rare-specialist-boost", type=float, default=RARE_SPECIALIST_BOOST, help="Weight boost factor for rare classes in specialist loss")
    p.add_argument("--rare-nonrare-weight", type=float, default=RARE_NONRARE_WEIGHT, help="Base weight scale for non-rare classes in specialist loss")
    p.add_argument("--rare-specialist-lr-scale", type=float, default=RARE_SPECIALIST_LR_SCALE, help="LR scale factor for rare specialist relative to main LR")
    p.add_argument("--rare-overlay-alpha", type=float, default=RARE_OVERLAY_ALPHA, help="Blend factor for rare specialist probabilities")
    p.add_argument("--rare-overlay-conf", type=float, default=RARE_OVERLAY_CONF, help="Confidence threshold to apply rare specialist overlay")
    p.add_argument("--ensemble-start-year", type=int, default=LATE_ENSEMBLE_START_YEAR, help="Enable multi-seed ensemble from this year")
    p.add_argument("--ensemble-seeds", type=int, default=LATE_ENSEMBLE_SEEDS, help="Number of seeds for late-slice ensemble inference")
    # Rare-class detection improvements
    p.add_argument("--focal-gamma", type=float, default=FOCAL_GAMMA, help="Focal loss exponent (higher = more focus on hard/rare pixels, default 3.0)")
    p.add_argument("--use-hard-neg-mining", action="store_true", help="Extra loss weight on misclassified rare-class pixels (hard negative mining)")
    p.add_argument("--hnm-strength", type=float, default=HNM_STRENGTH, help="Loss multiplier for hard rare-class errors (default 3.0)")
    p.add_argument("--rare-conf-boost", type=float, default=RARE_CONF_BOOST, help="Multiply rare-class probs by this factor before argmax at inference (default 1.5)")
    p.add_argument("--rare-centered-windows", action="store_true", help="Add extra training tiles centered on rare-class pixel locations")
    p.add_argument("--rare-centered-max-per-class", type=int, default=60, help="Max extra tiles per rare class for centered window sampling")
    p.add_argument("--inference-only", action="store_true", help="Skip training and only run inference on existing checkpoints")
    return p.parse_args()


def main():
    global OUT_DIR
    args = parse_args()
    skip_existing = not args.no_skip

    if args.out_dir is not None:
        OUT_DIR = args.out_dir
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"  OUT_DIR override: {OUT_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"=== Sequential Timeslice Config ===")
    print(f"  Steps/Slice: {args.steps}")
    print(f"  Workers:     {args.workers}")
    print(f"  Skip exist:  {skip_existing}")
    print(f"  Inference-only: {args.inference_only}")
    print(f"  Input Bands: {N_INPUT_BANDS_CHAIN} (12 climate + modern LC + prev predicted LC)")
    print(f"  Lambdas:     {LAMBDAS}  (CE, dist, focal, dice)")
    print(f"  Augment:     {AUGMENT}")
    print(f"  Warm-start:  {not args.no_warm_start}")
    print(f"  Late LR:     start={args.late_lr_start}, gamma={args.late_lr_gamma}, interval={args.late_lr_interval}")
    print(f"  Conf gate:   {args.conf_gate}")
    print(f"  ClassW EMA:  {args.class_weight_ema}")
    print(f"  ClassW shape: power={args.class_weight_power}, clip=[{args.class_weight_min}, {args.class_weight_max}]")
    print(
        f"  Rare samp:   {'on' if args.rare_oversample else 'off'}"
        f" (freq<{args.rare_freq_thresh}, strength={args.rare_oversample_strength}, max_w={args.rare_sampler_max_weight})"
    )
    print(f"  Dist loss:   {'on' if args.use_distance_loss else 'off'}")
    print(f"  Min valid:   {args.min_valid_pixels} px, step-scale={args.min_valid_scale}")
    print(f"  Temp loss:   lambda={args.lambda_temporal}, conf>={args.temporal_conf_thresh}")
    print(f"  TeacherForc: {args.tf_start} -> {args.tf_end}")
    print(f"  ModernDec:   start={args.modern_decay_start}, end={args.modern_decay_end}, min={args.modern_influence_min}")
    print(f"  Band scales: modern={args.modern_band_scale}, prev={args.prev_band_scale}")
    print(
        f"  Rare 2nd:    {'on' if args.rare_specialist else 'off'}"
        f" (steps_frac={args.rare_specialist_steps_frac}, boost={args.rare_specialist_boost},"
        f" lr_scale={args.rare_specialist_lr_scale},"
        f" nonrare_w={args.rare_nonrare_weight}, alpha={args.rare_overlay_alpha}, conf={args.rare_overlay_conf})"
    )
    print(f"  Ensemble:    seeds={args.ensemble_seeds}, start_year={args.ensemble_start_year}")
    print(f"  Force slices:{args.force_slices if args.force_slices else 'none'}")
    print(f"  Focal γ:     {args.focal_gamma}")
    print(f"  Hard neg:    {'on' if args.use_hard_neg_mining else 'off'} (strength={args.hnm_strength})")
    print(f"  Conf boost:  rare_conf_boost={args.rare_conf_boost}")
    print(f"  Centered w:  {'on' if args.rare_centered_windows else 'off'} (max_per_class={args.rare_centered_max_per_class})")
    print()

    # ── discover timeslices ──────────────────────────────────────────────────
    all_slices = get_valid_timeslices()
    chain_slices = [y for y in all_slices if y >= 1000]
    print(f"Gefundene Timeslices: {len(all_slices)}")
    print(f"Kette: {len(chain_slices)} Slices  "
          f"({chain_slices[0]} → ... → {chain_slices[-1]})")

    if args.slices and args.slice_range:
        print("❌ Bitte nutze entweder --slices ODER --slice-range (nicht beides zusammen).")
        sys.exit(1)

    if args.slices:
        # Validate requested slices are in the chain
        for y in args.slices:
            if y not in chain_slices:
                print(f"❌ Timeslice {y} nicht in der Kette!")
                sys.exit(1)
        run_slices = args.slices
        print(f"Nur gewünschte Slices: {run_slices}")
    elif args.slice_range:
        start, end = args.slice_range
        if start > end:
            start, end = end, start
        run_slices = [y for y in chain_slices if start <= y <= end]
        if not run_slices:
            print(f"❌ Keine verfügbaren Slices im Bereich [{start}, {end}].")
            sys.exit(1)
        print(f"Range-Slices: {start}..{end}  ->  {len(run_slices)} Slices")
    else:
        run_slices = chain_slices

    forced_slices = set(args.force_slices or [])
    for y in forced_slices:
        if y not in chain_slices:
            print(f"❌ Force-slice {y} nicht in der Kette!")
            sys.exit(1)

    # ── distance matrix (shared across all slices) ───────────────────────────
    dist_df = load_distance_csv(str(DIST_CSV))
    print(f"Distance CSV geladen: {dist_df.shape}")

    # ── main loop ────────────────────────────────────────────────────────────
    results: dict[int, dict] = {}
    prev_cw = None

    for si, year in enumerate(run_slices):
        print(f'\n{"="*70}')
        print(f"  Timeslice {si+1}/{len(run_slices)}: LCov_{year}")
        print(f'{"="*70}')

        pred_tif = predicted_tif_path(year)
        ckpt_file = checkpoint_path(year)
        rare_ckpt_file = checkpoint_rare_path(year)
        force_this = year in forced_slices
        if force_this:
            print("  🔁 Override aktiv — Slice wird trotz vorhandener Outputs neu gerechnet")

        ready_main = pred_tif.exists() and ckpt_file.exists()
        ready_rare = (not args.rare_specialist) or rare_ckpt_file.exists()
        
        if args.inference_only:
            # Inference-only mode: load checkpoints and run inference
            if not (ckpt_file.exists()):
                print(f"  ❌ Checkpoint nicht gefunden: {ckpt_file}")
                results[year] = {"status": "error", "msg": "Main checkpoint missing"}
                continue
            
            print("  Inference-only Mode: lade Checkpoints und führe Inference aus")
            try:
                # Load classes and prepare inputs
                label_tif = paleo_label_tif(year)
                band_csv = paleo_band_csv(year)
                classes = load_band_mapping(str(band_csv))
                prev_pred_tif = get_previous_prediction_tif(year, chain_slices)
                prev_conf_tif = get_previous_confidence_tif(year, chain_slices)
                climate_mean, climate_std = compute_or_load_climate_stats()
                modern_influence = modern_influence_for_year(
                    year,
                    start_year=args.modern_decay_start,
                    end_year=args.modern_decay_end,
                    min_influence=args.modern_influence_min,
                )
                
                # Load main model
                model = UNet(in_ch=N_INPUT_BANDS_CHAIN, classes=len(classes), base=64).to(device)
                ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"], strict=True)
                print(f"  ✓ Main model geladen: {ckpt_file.name}")
                
                # Load rare specialist if available
                rare_model = None
                rare_class_ids = None
                if args.rare_specialist and rare_ckpt_file.exists():
                    rare_ckpt = torch.load(rare_ckpt_file, map_location=device, weights_only=False)
                    rare_class_ids = rare_ckpt.get("rare_class_ids", [])
                    if rare_class_ids:
                        rare_model = UNet(in_ch=N_INPUT_BANDS_SPECIALIST, classes=len(classes), base=64).to(device)
                        rare_model.load_state_dict(rare_ckpt["model_state_dict"], strict=True)
                        print(f"  ✓ Rare specialist model geladen: {rare_ckpt_file.name}")
                
                # Run inference
                run_inference(
                    model,
                    year,
                    classes,
                    prev_pred_tif,
                    device,
                    climate_mean=climate_mean,
                    climate_std=climate_std,
                    prev_conf_tif=prev_conf_tif,
                    conf_gate=args.conf_gate,
                    teacher_forcing_ratio=args.tf_end,
                    modern_influence=modern_influence,
                    modern_band_scale=args.modern_band_scale,
                    prev_band_scale=args.prev_band_scale,
                    rare_model=rare_model,
                    rare_class_ids=rare_class_ids,
                    rare_overlay_alpha=args.rare_overlay_alpha,
                    rare_overlay_conf=args.rare_overlay_conf,
                    rare_conf_boost=args.rare_conf_boost,
                )
                
                results[year] = {"status": "done", "pred_tif": str(pred_tif), "mode": "inference_only"}
                del model
                if rare_model is not None:
                    del rare_model
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"  ❌ Inference-only Fehler: {e}")
                results[year] = {"status": "error", "msg": str(e)}
                continue
        elif skip_existing and (not force_this) and ready_main and ready_rare:
            print("  ⏭ Überspringe — Prediction + Checkpoint existieren bereits")
            results[year] = {"status": "skipped", "pred_tif": str(pred_tif)}
            continue

        try:
            result = train_one_slice(
                year, chain_slices, dist_df, device,
                max_steps=args.steps,
                num_workers=args.workers,
                warm_start=(not args.no_warm_start),
                base_lr=LR,
                lr_decay_start_year=args.late_lr_start,
                lr_decay_gamma=args.late_lr_gamma,
                lr_decay_interval=args.late_lr_interval,
                class_weight_ema=args.class_weight_ema,
                class_weight_power=args.class_weight_power,
                class_weight_min=args.class_weight_min,
                class_weight_max=args.class_weight_max,
                prev_class_weights=prev_cw,
                rare_oversample=args.rare_oversample,
                rare_freq_thresh=args.rare_freq_thresh,
                rare_oversample_strength=args.rare_oversample_strength,
                rare_sampler_max_weight=args.rare_sampler_max_weight,
                use_distance_loss=args.use_distance_loss,
                min_valid_pixels=args.min_valid_pixels,
                min_valid_scale_steps=args.min_valid_scale,
                lambda_temporal=args.lambda_temporal,
                temporal_conf_thresh=args.temporal_conf_thresh,
                conf_gate=args.conf_gate,
                tf_start=args.tf_start,
                tf_end=args.tf_end,
                modern_decay_start_year=args.modern_decay_start,
                modern_decay_end_year=args.modern_decay_end,
                modern_influence_min=args.modern_influence_min,
                modern_band_scale=args.modern_band_scale,
                prev_band_scale=args.prev_band_scale,
                use_rare_specialist=args.rare_specialist,
                rare_specialist_steps_frac=args.rare_specialist_steps_frac,
                rare_specialist_boost=args.rare_specialist_boost,
                rare_nonrare_weight=args.rare_nonrare_weight,
                rare_specialist_lr_scale=args.rare_specialist_lr_scale,
                rare_overlay_alpha=args.rare_overlay_alpha,
                rare_overlay_conf=args.rare_overlay_conf,
                ensemble_start_year=args.ensemble_start_year,
                ensemble_seeds=args.ensemble_seeds,
                focal_gamma=args.focal_gamma,
                use_hard_neg_mining=args.use_hard_neg_mining,
                hnm_strength=args.hnm_strength,
                rare_conf_boost=args.rare_conf_boost,
                rare_centered_windows=args.rare_centered_windows,
                rare_centered_max_per_class=args.rare_centered_max_per_class,
            )
            results[year] = result
            if "class_weights" in result:
                prev_cw = np.array(result["class_weights"], dtype=float)
        except FileNotFoundError as e:
            print(f"  ❌ FEHLER: {e}")
            results[year] = {"status": "error", "msg": str(e)}
            break  # chain broken
        except Exception as e:
            print(f"  ❌ Unerwarteter Fehler: {e}")
            results[year] = {"status": "error", "msg": str(e)}
            break

    # ── summary ──────────────────────────────────────────────────────────────
    n_done = len([r for r in results.values() if r.get("status") == "done"])
    n_skip = len([r for r in results.values() if r.get("status") == "skipped"])
    n_err  = len([r for r in results.values() if r.get("status") == "error"])

    print(f'\n{"="*70}')
    print(f"  FERTIG — {n_done} trainiert, {n_skip} übersprungen, {n_err} Fehler")
    print(f'{"="*70}')

    # Save log CSV
    rows = []
    for year in run_slices:
        r = results.get(year, {"status": "not_run"})
        rows.append({
            "year": year,
            "status": r["status"],
            "loss": r.get("final_loss", ""),
            "acc": r.get("final_acc", ""),
            "time_s": r.get("train_time", ""),
            "pred_tif": Path(r["pred_tif"]).name if "pred_tif" in r else "",
        })
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "timeslice_training_log.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Log: {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
