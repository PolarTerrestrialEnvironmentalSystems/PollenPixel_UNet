#!/usr/bin/env python3
"""Seed-based label propagation baseline for paleo land cover.

Idea:
- start from reliable observed pixels (seeds)
- iteratively expand labels into neighboring unlabeled land pixels
- use a weighted score from:
  1) neighborhood support (region-growing behavior)
  2) climate-feature similarity to class prototypes
  3) global class prior from seeds

This is a lightweight alternative/complement to U-Net for sparse/noisy labels.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio as rio

# Ensure project root is importable when this file is run as script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import BAND_CSV, INPUT_TIF, LABEL_TIF, MODERN_LC_TIF, SEA_MASK_TIF
from utils.dist_matrix import load_band_mapping


UNLABELED = -1
MODERN_NODATA_SENTINEL = 255


def _load_modern_mapping(path: Path | None) -> dict[int, int] | None:
    if path is None:
        return None
    mapping: dict[int, int] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) < 2:
                continue
            try:
                src = int(row[0])
                dst = int(row[1])
            except ValueError:
                # allow header or non-integer rows
                continue
            mapping[src] = dst
    return mapping or None


def _apply_modern_mapping(
    modern_lc: np.ndarray,
    mapping: dict[int, int] | None,
    nodata: float | int | None,
) -> np.ndarray:
    mapped = modern_lc.astype(np.int32, copy=True)
    if nodata is not None:
        mapped[mapped == int(nodata)] = MODERN_NODATA_SENTINEL

    if mapping is None:
        return mapped

    out = np.full_like(mapped, MODERN_NODATA_SENTINEL, dtype=np.int32)
    for src, dst in mapping.items():
        out[mapped == src] = dst
    return out


def _zscore_per_band(x: np.ndarray, nodata: float | int | None = None) -> np.ndarray:
    """Per-band z-score with robust NaN handling.

    Args:
        x: [C,H,W]
        nodata: optional nodata value
    """
    y = x.astype(np.float32, copy=True)
    if nodata is not None:
        y[y == nodata] = np.nan

    mean = np.nanmean(y, axis=(1, 2), keepdims=True)
    std = np.nanstd(y, axis=(1, 2), keepdims=True)

    mean = np.where(np.isnan(mean), 0.0, mean)
    std = np.where((~np.isfinite(std)) | (std < 1e-6), 1.0, std)
    y = (y - mean) / std
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y


def _compute_obs_ok(obs_mask: np.ndarray, has_votes: np.ndarray) -> np.ndarray:
    """Auto-detect observed-mask polarity using overlap with has_votes."""
    obs_a = obs_mask > 0
    obs_b = obs_mask == 0
    overlap_a = int((obs_a & has_votes).sum())
    overlap_b = int((obs_b & has_votes).sum())
    return obs_a if overlap_a >= overlap_b else obs_b


def _neighbor_support(labels_idx: np.ndarray, valid_mask: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute normalized 8-neighborhood class support per pixel.

    Returns:
        support: [K,H,W] with values in [0,1]
    """
    h, w = labels_idx.shape
    support = np.zeros((n_classes, h, w), dtype=np.float32)

    # 8-neighborhood shifts
    shifts = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for c in range(n_classes):
        cls = (labels_idx == c) & valid_mask
        votes = np.zeros((h, w), dtype=np.float32)
        for dy, dx in shifts:
            votes += np.roll(cls, shift=(dy, dx), axis=(0, 1)).astype(np.float32)

        # remove wrapped borders introduced by np.roll
        votes[0, :] = 0.0
        votes[-1, :] = 0.0
        votes[:, 0] = 0.0
        votes[:, -1] = 0.0

        support[c] = votes / 8.0

    return support


def _class_prototypes(feat: np.ndarray, labels_idx: np.ndarray, seed_mask: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute class prototypes in feature space from seed pixels.

    Args:
        feat: [C,H,W]
    Returns:
        proto: [K,C]
    """
    c, _, _ = feat.shape
    proto = np.zeros((n_classes, c), dtype=np.float32)

    seed_count = 0
    for k in range(n_classes):
        m = seed_mask & (labels_idx == k)
        if m.any():
            vals = feat[:, m]  # [C,N]
            proto[k] = vals.mean(axis=1)
            seed_count += 1

    # fallback: global mean where class has no seed
    global_mean = feat[:, seed_mask].mean(axis=1) if seed_mask.any() else np.zeros((c,), dtype=np.float32)
    for k in range(n_classes):
        if not np.isfinite(proto[k]).all() or (proto[k] == 0).all():
            proto[k] = global_mean

    if seed_count == 0:
        raise RuntimeError("No seed pixels found. Try lowering --seed-confidence.")

    return proto


def _climate_similarity(feat: np.ndarray, proto: np.ndarray) -> np.ndarray:
    """Negative squared distance similarity from pixel features to class prototypes.

    Args:
        feat: [C,H,W]
        proto: [K,C]
    Returns:
        sim: [K,H,W] scaled to [0,1]
    """
    c, h, w = feat.shape
    k = proto.shape[0]

    x = feat.reshape(c, -1).T  # [HW,C]
    # dist2 for each class prototype
    sim = np.empty((k, x.shape[0]), dtype=np.float32)
    for i in range(k):
        d2 = ((x - proto[i]) ** 2).sum(axis=1)
        sim[i] = -d2

    # class-wise stable scaling to [0,1]
    s_min = sim.min(axis=1, keepdims=True)
    s_max = sim.max(axis=1, keepdims=True)
    denom = np.where((s_max - s_min) < 1e-6, 1.0, (s_max - s_min))
    sim = (sim - s_min) / denom

    return sim.reshape(k, h, w)


def _softmax_channels(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    y = x / max(temperature, 1e-6)
    y = y - y.max(axis=0, keepdims=True)
    ey = np.exp(y)
    return ey / np.clip(ey.sum(axis=0, keepdims=True), 1e-6, None)


def propagate_labels(
    votes: np.ndarray,
    obs_mask: np.ndarray,
    sea: np.ndarray,
    climate: np.ndarray,
    modern_lc: np.ndarray | None,
    class_codes: np.ndarray,
    climate_nodata: float | int | None,
    seed_confidence: float,
    w_neighbor: float,
    w_climate: float,
    w_prior: float,
    w_modern: float,
    max_iter: int,
    assign_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run iterative label propagation.

    Returns:
        pred_code: [H,W] predicted class codes, 255 on invalid pixels
        conf: [H,W] max class probability in final score
    """
    n_classes, h, w = votes.shape

    has_votes = votes.sum(axis=0) > 0
    obs_ok = _compute_obs_ok(obs_mask=obs_mask, has_votes=has_votes)
    land = sea == 0

    # soft labels and initial seed labels
    alpha0 = 0.05
    alpha = votes + alpha0
    y_soft = alpha / np.clip(alpha.sum(axis=0, keepdims=True), 1e-6, None)

    tgt_idx = y_soft.argmax(axis=0).astype(np.int16)
    tgt_conf = y_soft.max(axis=0)

    seed_mask = obs_ok & land & has_votes & (tgt_conf >= seed_confidence)

    labels_idx = np.full((h, w), UNLABELED, dtype=np.int16)
    labels_idx[seed_mask] = tgt_idx[seed_mask]

    # climate features + prototypes
    feat = _zscore_per_band(climate, nodata=climate_nodata)
    proto = _class_prototypes(feat=feat, labels_idx=tgt_idx, seed_mask=seed_mask, n_classes=n_classes)
    sim = _climate_similarity(feat=feat, proto=proto)  # [K,H,W]

    # seed prior per class
    prior = np.zeros((n_classes,), dtype=np.float32)
    for c in range(n_classes):
        prior[c] = float((seed_mask & (tgt_idx == c)).sum())
    prior = prior / np.clip(prior.sum(), 1e-6, None)
    prior_map = np.repeat(prior[:, None, None], repeats=h, axis=1)
    prior_map = np.repeat(prior_map, repeats=w, axis=2)

    # modern landcover prior per class (soft 0/1 match)
    if modern_lc is None:
        modern_score = np.zeros((n_classes, h, w), dtype=np.float32)
    else:
        modern_score = np.zeros((n_classes, h, w), dtype=np.float32)
        modern_valid = modern_lc != MODERN_NODATA_SENTINEL
        for i, code in enumerate(class_codes):
            modern_score[i] = ((modern_lc == code) & modern_valid).astype(np.float32)

    # valid area for propagation
    valid = land

    prev_labeled = int((labels_idx >= 0).sum())
    for it in range(1, max_iter + 1):
        support = _neighbor_support(labels_idx=labels_idx, valid_mask=(labels_idx >= 0), n_classes=n_classes)

        score = (
            w_neighbor * support
            + w_climate * sim
            + w_prior * prior_map
            + w_modern * modern_score
        )

        prob = _softmax_channels(score, temperature=1.0)
        top1 = prob.argmax(axis=0).astype(np.int16)
        conf = prob.max(axis=0)

        candidate = valid & (labels_idx == UNLABELED) & (conf >= assign_threshold)
        newly = int(candidate.sum())
        if newly == 0:
            print(f"[iter {it}] no new assignments -> stop")
            break

        labels_idx[candidate] = top1[candidate]

        now_labeled = int((labels_idx >= 0).sum())
        print(f"[iter {it}] +{newly} new, labeled={now_labeled}")

        if now_labeled == prev_labeled:
            break
        prev_labeled = now_labeled

    # fallback fill for remaining valid unlabeled pixels (argmax of non-neighbor terms)
    remaining = valid & (labels_idx == UNLABELED)
    if remaining.any():
        fallback_score = w_climate * sim + w_prior * prior_map + w_modern * modern_score
        fallback_top = fallback_score.argmax(axis=0).astype(np.int16)
        labels_idx[remaining] = fallback_top[remaining]
        print(f"[fallback] filled remaining {int(remaining.sum())} pixels")

    # convert idx -> class code
    pred_code = np.full((h, w), 255, dtype=np.uint8)
    in_valid = valid & (labels_idx >= 0)
    pred_code[in_valid] = class_codes[labels_idx[in_valid]]

    # final confidence map
    final_support = _neighbor_support(labels_idx=labels_idx, valid_mask=(labels_idx >= 0), n_classes=n_classes)
    final_score = w_neighbor * final_support + w_climate * sim + w_prior * prior_map + w_modern * modern_score
    final_prob = _softmax_channels(final_score, temperature=1.0)
    conf = final_prob.max(axis=0).astype(np.float32)
    conf[~valid] = 0.0

    return pred_code, conf


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed-based label propagation baseline")
    ap.add_argument("--label-tif", type=Path, default=LABEL_TIF)
    ap.add_argument("--input-tif", type=Path, default=INPUT_TIF)
    ap.add_argument("--sea-mask-tif", type=Path, default=SEA_MASK_TIF)
    ap.add_argument("--band-csv", type=Path, default=BAND_CSV)
    ap.add_argument("--modern-lc-tif", type=Path, default=MODERN_LC_TIF)

    ap.add_argument(
        "--out-tif",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/landcover_LCov1000_propagated.tif"),
    )
    ap.add_argument("--out-conf-tif", type=Path, default=None, help="Optional confidence GeoTIFF")

    ap.add_argument("--seed-confidence", type=float, default=0.65)
    ap.add_argument("--max-iter", type=int, default=40)
    ap.add_argument("--assign-threshold", type=float, default=0.45)

    ap.add_argument("--w-neighbor", type=float, default=0.60)
    ap.add_argument("--w-climate", type=float, default=0.35)
    ap.add_argument("--w-prior", type=float, default=0.05)
    ap.add_argument("--w-modern", type=float, default=0.25)
    ap.add_argument("--modern-map-csv", type=Path, default=None)
    ap.add_argument("--modern-nodata", type=int, default=None)

    args = ap.parse_args()

    classes = load_band_mapping(str(args.band_csv))
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)
    n_classes = len(class_codes)

    print(f"[info] classes={n_classes}")
    print(
        f"[info] weights: neighbor={args.w_neighbor:.2f}, climate={args.w_climate:.2f}, "
        f"prior={args.w_prior:.2f}, modern={args.w_modern:.2f}"
    )

    with (
        rio.open(args.label_tif) as L,
        rio.open(args.input_tif) as X,
        rio.open(args.sea_mask_tif) as S,
        rio.open(args.modern_lc_tif) as M,
    ):
        if (L.width, L.height) != (X.width, X.height) or (L.width, L.height) != (S.width, S.height):
            raise ValueError("Shape mismatch among label/input/sea rasters")
        if (L.width, L.height) != (M.width, M.height):
            raise ValueError("Shape mismatch between label and modern LC raster")

        votes = L.read(indexes=range(1, n_classes + 1)).astype(np.float32)
        obs = L.read(n_classes + 1)
        climate = X.read(indexes=range(1, min(12, X.count) + 1)).astype(np.float32)
        sea = S.read(1)
        modern_lc = M.read(1)
        modern_nodata = args.modern_nodata if args.modern_nodata is not None else M.nodata
        modern_map = _load_modern_mapping(args.modern_map_csv)
        modern_lc = _apply_modern_mapping(modern_lc, mapping=modern_map, nodata=modern_nodata)

        pred_code, conf = propagate_labels(
            votes=votes,
            obs_mask=obs,
            sea=sea,
            climate=climate,
            modern_lc=modern_lc,
            class_codes=class_codes,
            climate_nodata=X.nodata,
            seed_confidence=args.seed_confidence,
            w_neighbor=args.w_neighbor,
            w_climate=args.w_climate,
            w_prior=args.w_prior,
            w_modern=args.w_modern,
            max_iter=args.max_iter,
            assign_threshold=args.assign_threshold,
        )

        profile = L.profile.copy()

    args.out_tif.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype=rio.uint8, nodata=255, compress="lzw")

    with rio.open(args.out_tif, "w", **out_profile) as dst:
        dst.write(pred_code, 1)

    print(f"[ok] wrote propagated map: {args.out_tif}")

    if args.out_conf_tif is not None:
        conf_profile = profile.copy()
        conf_profile.update(count=1, dtype=rio.float32, nodata=0.0, compress="lzw")
        args.out_conf_tif.parent.mkdir(parents=True, exist_ok=True)
        with rio.open(args.out_conf_tif, "w", **conf_profile) as dst:
            dst.write(conf.astype(np.float32), 1)
        print(f"[ok] wrote confidence map: {args.out_conf_tif}")


if __name__ == "__main__":
    main()
