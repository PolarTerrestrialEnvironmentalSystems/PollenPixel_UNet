#!/usr/bin/env python3
"""Chain seed-based label propagation across timeslices.

For the first year, modern-lc input is a provided start raster.
For each following year, modern-lc input is the propagated output from
the previous processed year.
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

from config.paths import (  # noqa: E402
    INPUT_TIF,
    MODERN_LC_TIF,
    PALEO_ROOT,
    SEA_MASK_TIF,
    list_timeslices,
    paleo_band_csv,
    paleo_label_tif,
)
from tools.propagate_labels import _compute_accuracy, propagate_labels  # noqa: E402
from utils.dist_matrix import load_band_mapping  # noqa: E402

try:  # Prefer U-Net output location from paths2 if available.
    from config.paths2 import OUT_DIR as UNET_OUT_DIR  # noqa: E402
except Exception:
    UNET_OUT_DIR = PROJECT_ROOT / "output"


def _parse_years(raw: str | None) -> list[str]:
    if not raw:
        return list_timeslices()
    out = [x.strip() for x in raw.split(",") if x.strip()]
    if not out:
        raise ValueError("--years was provided but no valid years were parsed")
    return out


def _sort_years(years: list[str], ascending: bool) -> list[str]:
    return sorted(years, key=lambda y: float(y), reverse=not ascending)


def _evaluate_year_accuracy(year: str, pred_code: np.ndarray, sea_mask_tif: Path) -> tuple[float, int, int, str, int, int]:
    """Evaluate one prediction map against vote_counts target for a year."""
    label_tif = paleo_label_tif(year)
    band_csv = paleo_band_csv(year)
    classes = load_band_mapping(str(band_csv))
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)
    n_classes = len(class_codes)

    with rio.open(label_tif) as L, rio.open(sea_mask_tif) as S:
        votes = L.read(indexes=range(1, n_classes + 1)).astype(np.float32)
        obs = L.read(n_classes + 1)
        sea = S.read(1)

    return _compute_accuracy(
        pred_code=pred_code,
        votes=votes,
        obs_mask=obs,
        sea=sea,
        class_codes=class_codes,
        pred_nodata=255,
    )


def _fuse_with_unet(
    year: str,
    prop_pred: np.ndarray,
    prop_conf: np.ndarray,
    sea_mask_tif: Path,
    unet_dir: Path,
    hybrid_out_dir: Path,
    fuse_w_unet: float,
    fuse_w_prop: float,
    fuse_unet_conf_threshold: float,
    fuse_prop_conf_threshold: float,
    write_hybrid_conf: bool,
) -> dict[str, float | int] | None:
    """Fuse U-Net and propagation outputs using confidence-gated weighted selection."""
    unet_pred_tif = unet_dir / f"landcover_LCov{year}_predicted.tif"
    unet_conf_tif = unet_dir / f"landcover_LCov{year}_confidence.tif"

    if not unet_pred_tif.exists() or not unet_conf_tif.exists():
        print(f"[hybrid][{year}] skip: missing U-Net files in {unet_dir}")
        return None

    with rio.open(unet_pred_tif) as Up, rio.open(unet_conf_tif) as Uc:
        unet_pred = Up.read(1)
        unet_conf = Uc.read(1).astype(np.float32)
        unet_nodata = Up.nodata
        profile = Up.profile.copy()

    if unet_pred.shape != prop_pred.shape or unet_conf.shape != prop_conf.shape:
        print(
            f"[hybrid][{year}] skip: shape mismatch unet_pred={unet_pred.shape} "
            f"unet_conf={unet_conf.shape} prop={prop_pred.shape}"
        )
        return None

    valid_unet = np.ones(unet_pred.shape, dtype=bool) if unet_nodata is None else (unet_pred != unet_nodata)
    valid_prop = prop_pred != 255

    # Gated weighted scores (blocked source gets -1 so the other source wins if valid).
    gated_u = np.where(valid_unet & (unet_conf >= fuse_unet_conf_threshold), fuse_w_unet * unet_conf, -1.0)
    gated_p = np.where(valid_prop & (prop_conf >= fuse_prop_conf_threshold), fuse_w_prop * prop_conf, -1.0)

    choose_unet = gated_u >= gated_p

    # If both are gated off, fallback to raw weighted confidence among valid sources.
    raw_u = np.where(valid_unet, fuse_w_unet * unet_conf, -1.0)
    raw_p = np.where(valid_prop, fuse_w_prop * prop_conf, -1.0)
    both_blocked = (gated_u < 0.0) & (gated_p < 0.0)
    choose_unet[both_blocked] = raw_u[both_blocked] >= raw_p[both_blocked]

    hybrid_pred = np.where(choose_unet, unet_pred, prop_pred).astype(np.uint8)
    hybrid_conf = np.where(choose_unet, unet_conf, prop_conf).astype(np.float32)

    both_invalid = (~valid_unet) & (~valid_prop)
    hybrid_pred[both_invalid] = 255
    hybrid_conf[both_invalid] = 0.0

    with rio.open(sea_mask_tif) as S:
        land = S.read(1) == 0
    eval_mask = land & valid_unet & valid_prop
    override_count = int(((hybrid_pred != prop_pred) & eval_mask).sum())
    eval_n = int(eval_mask.sum())
    override_ratio = float(override_count / eval_n) if eval_n > 0 else 0.0

    hybrid_out_dir.mkdir(parents=True, exist_ok=True)
    out_pred_tif = hybrid_out_dir / f"landcover_LCov{year}_hybrid.tif"
    out_conf_tif = hybrid_out_dir / f"landcover_LCov{year}_hybrid_conf.tif"

    pred_profile = profile.copy()
    pred_profile.update(count=1, dtype=rio.uint8, nodata=255, compress="lzw")
    with rio.open(out_pred_tif, "w", **pred_profile) as dst:
        dst.write(hybrid_pred, 1)

    if write_hybrid_conf:
        conf_profile = profile.copy()
        conf_profile.update(count=1, dtype=rio.float32, nodata=0.0, compress="lzw")
        with rio.open(out_conf_tif, "w", **conf_profile) as dst:
            dst.write(hybrid_conf.astype(np.float32), 1)

    acc, n_valid, n_correct, polarity, overlap_a, overlap_b = _evaluate_year_accuracy(
        year=year,
        pred_code=hybrid_pred,
        sea_mask_tif=sea_mask_tif,
    )

    print(f"[ok-hybrid][{year}] wrote hybrid map: {out_pred_tif}")
    if write_hybrid_conf:
        print(f"[ok-hybrid][{year}] wrote hybrid confidence: {out_conf_tif}")
    print(
        f"[acc-hybrid][{year}] obs_polarity={polarity} overlap_a={overlap_a} overlap_b={overlap_b} "
        f"n_valid={n_valid} n_correct={n_correct} accuracy={acc:.6f} accuracy_pct={acc*100.0:.3f}"
    )
    print(
        f"[diag-hybrid][{year}] override_count={override_count} override_pct={override_ratio*100.0:.2f}"
    )
    return {
        "override_count": override_count,
        "override_eval_n": eval_n,
        "override_ratio": override_ratio,
        "hybrid_acc": acc,
    }


def _run_one(
    year: str,
    input_tif: Path,
    sea_mask_tif: Path,
    modern_lc: np.ndarray,
    modern_static_lc: np.ndarray,
    out_tif: Path,
    out_conf_tif: Path | None,
    seed_confidence: float,
    w_neighbor: float,
    w_climate: float,
    w_prior: float,
    w_modern_lc: float,
    w_modern_static: float,
    max_iter: int,
    assign_threshold: float,
    iter_assign_decay: float,
    iter_min_assign_threshold: float,
    target_new_per_iter: int,
    min_frontier_support: float,
    max_new_per_iter: int,
    min_new_per_iter: int,
    early_stop_patience: int,
    min_iters_before_early_stop: int,
    neighbor_radius_start: int,
    neighbor_radius_end: int,
    neighbor_radius_anneal_iters: int,
    neighbor_distance_weighted: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    label_tif = paleo_label_tif(year)
    band_csv = paleo_band_csv(year)

    if not label_tif.exists():
        raise FileNotFoundError(f"Missing label tif for year {year}: {label_tif}")
    if not band_csv.exists():
        raise FileNotFoundError(f"Missing band csv for year {year}: {band_csv}")

    classes = load_band_mapping(str(band_csv))
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)
    n_classes = len(class_codes)

    with rio.open(label_tif) as L, rio.open(input_tif) as X, rio.open(sea_mask_tif) as S:
        if (
            (L.width, L.height) != (X.width, X.height)
            or (L.width, L.height) != (S.width, S.height)
        ):
            raise ValueError(
                f"Shape mismatch for year {year}: "
                f"label={L.height}x{L.width}, input={X.height}x{X.width}, "
                f"sea={S.height}x{S.width}"
            )

        if modern_lc.shape != (L.height, L.width):
            raise ValueError(
                f"Shape mismatch for year {year}: modern array={modern_lc.shape}, "
                f"expected={(L.height, L.width)}"
            )
        if modern_static_lc.shape != (L.height, L.width):
            raise ValueError(
                f"Shape mismatch for year {year}: modern_static array={modern_static_lc.shape}, "
                f"expected={(L.height, L.width)}"
            )

        votes = L.read(indexes=range(1, n_classes + 1)).astype(np.float32)
        obs = L.read(n_classes + 1)
        climate = X.read(indexes=range(1, min(12, X.count) + 1)).astype(np.float32)
        sea = S.read(1)

        pred_code, conf, prop_stats = propagate_labels(
            votes=votes,
            obs_mask=obs,
            sea=sea,
            climate=climate,
            modern_lc=modern_lc,
            modern_static_lc=modern_static_lc,
            class_codes=class_codes,
            climate_nodata=X.nodata,
            seed_confidence=seed_confidence,
            w_neighbor=w_neighbor,
            w_climate=w_climate,
            w_prior=w_prior,
            w_modern_lc=w_modern_lc,
            w_modern_static=w_modern_static,
            max_iter=max_iter,
            assign_threshold=assign_threshold,
            iter_assign_decay=iter_assign_decay,
            iter_min_assign_threshold=iter_min_assign_threshold,
            target_new_per_iter=target_new_per_iter,
            min_frontier_support=min_frontier_support,
            max_new_per_iter=max_new_per_iter,
            min_new_per_iter=min_new_per_iter,
            early_stop_patience=early_stop_patience,
            min_iters_before_early_stop=min_iters_before_early_stop,
            neighbor_radius_start=neighbor_radius_start,
            neighbor_radius_end=neighbor_radius_end,
            neighbor_radius_anneal_iters=neighbor_radius_anneal_iters,
            neighbor_distance_weighted=neighbor_distance_weighted,
        )

        acc, n_valid, n_correct, polarity, overlap_a, overlap_b = _compute_accuracy(
            pred_code=pred_code,
            votes=votes,
            obs_mask=obs,
            sea=sea,
            class_codes=class_codes,
            pred_nodata=255,
        )

        profile = L.profile.copy()

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype=rio.uint8, nodata=255, compress="lzw")
    with rio.open(out_tif, "w", **out_profile) as dst:
        dst.write(pred_code, 1)

    print(f"[ok][{year}] wrote propagated map: {out_tif}")
    print(
        f"[acc][{year}] obs_polarity={polarity} overlap_a={overlap_a} overlap_b={overlap_b} "
        f"n_valid={n_valid} n_correct={n_correct} accuracy={acc:.6f} accuracy_pct={acc*100.0:.3f}"
    )

    if out_conf_tif is not None:
        out_conf_tif.parent.mkdir(parents=True, exist_ok=True)
        conf_profile = profile.copy()
        conf_profile.update(count=1, dtype=rio.float32, nodata=0.0, compress="lzw")
        with rio.open(out_conf_tif, "w", **conf_profile) as dst:
            dst.write(conf.astype(np.float32), 1)
        print(f"[ok][{year}] wrote confidence map: {out_conf_tif}")

    run_diag: dict[str, float | int] = {
        "accuracy": acc,
        "n_valid": n_valid,
        "n_correct": n_correct,
        "prop_valid_land": int(prop_stats["valid_land"]),
        "prop_seed": int(prop_stats["seed_count"]),
        "prop_iter": int(prop_stats["iter_assigned"]),
        "prop_fallback": int(prop_stats["fallback_assigned"]),
    }
    return pred_code, conf, run_diag


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run label propagation as a chain across timeslices using previous output as modern-lc input"
    )
    ap.add_argument(
        "--years",
        type=str,
        default=None,
        help="Comma-separated years (example: 1000,2000,3000). Default: all available timeslices.",
    )
    ap.add_argument(
        "--descending",
        action="store_true",
        help="Process years in descending order (default: ascending).",
    )
    ap.add_argument("--input-tif", type=Path, default=INPUT_TIF)
    ap.add_argument("--sea-mask-tif", type=Path, default=SEA_MASK_TIF)
    ap.add_argument(
        "--start-modern-lc-tif",
        type=Path,
        default=MODERN_LC_TIF,
        help="Modern landcover raster used only for the first year in chain.",
    )
    ap.add_argument(
        "--modern-static-lc-tif",
        type=Path,
        default=MODERN_LC_TIF,
        help="Additional static modern-timeslice raster used in every year.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "output",
        help="Directory to store chain outputs.",
    )
    ap.add_argument(
        "--unet-dir",
        type=Path,
        default=UNET_OUT_DIR,
        help="Directory with U-Net files: landcover_LCov{year}_predicted.tif and _confidence.tif",
    )
    ap.add_argument(
        "--hybrid-out-dir",
        type=Path,
        default=PROJECT_ROOT / "output",
        help="Directory to store hybrid outputs.",
    )
    ap.add_argument(
        "--write-hybrid-conf",
        action="store_true",
        help="Also write hybrid confidence maps.",
    )
    ap.add_argument(
        "--out-name-template",
        type=str,
        default="landcover_LCov{year}_propagated_chain.tif",
        help="Filename template for propagated output.",
    )
    ap.add_argument(
        "--write-conf",
        action="store_true",
        help="Also write confidence map for each year.",
    )
    ap.add_argument(
        "--conf-name-template",
        type=str,
        default="landcover_LCov{year}_propagated_chain_conf.tif",
        help="Filename template for confidence output.",
    )

    ap.add_argument("--seed-confidence", type=float, default=0.65)
    ap.add_argument("--max-iter", type=int, default=25)
    ap.add_argument("--assign-threshold", type=float, default=0.12)
    ap.add_argument(
        "--min-assign-threshold",
        type=float,
        default=0.09,
        help="Lower bound for adaptive assign-threshold.",
    )
    ap.add_argument(
        "--assign-threshold-decay",
        type=float,
        default=0.995,
        help="Per-step decay for assign-threshold in chain.",
    )
    ap.add_argument(
        "--iter-assign-decay",
        type=float,
        default=0.92,
        help="Per-iteration decay for assign threshold inside one year.",
    )
    ap.add_argument(
        "--iter-min-assign-threshold",
        type=float,
        default=0.082,
        help="Lower bound for per-iteration assign threshold inside one year.",
    )
    ap.add_argument(
        "--target-new-per-iter",
        type=int,
        default=100000,
        help="If no pixel passes threshold, force-assign top-k confident frontier pixels.",
    )
    ap.add_argument(
        "--min-frontier-support",
        type=float,
        default=0.15,
        help="Require at least this top1-neighbor support (fraction of 8-neighbors) for iterative assignment.",
    )
    ap.add_argument(
        "--max-new-per-iter",
        type=int,
        default=1200000,
        help="Hard cap on newly assigned pixels per iteration; <=0 disables cap.",
    )
    ap.add_argument(
        "--min-new-per-iter",
        type=int,
        default=250000,
        help="Low-gain threshold: if newly assigned pixels stay below this value, stop early.",
    )
    ap.add_argument(
        "--early-stop-patience",
        type=int,
        default=1,
        help="Number of consecutive low-gain iterations before early stop; 0 disables.",
    )
    ap.add_argument(
        "--min-iters-before-early-stop",
        type=int,
        default=8,
        help="Do not apply low-gain early stop before this iteration.",
    )
    ap.add_argument(
        "--neighbor-radius-start",
        type=int,
        default=3,
        help="Neighborhood radius at early iterations.",
    )
    ap.add_argument(
        "--neighbor-radius-end",
        type=int,
        default=1,
        help="Neighborhood radius at late iterations.",
    )
    ap.add_argument(
        "--neighbor-radius-anneal-iters",
        type=int,
        default=12,
        help="Number of iterations to transition from start radius to end radius.",
    )
    ap.add_argument(
        "--neighbor-distance-weighted",
        action="store_true",
        help="Use 1/distance weighting inside the neighborhood.",
    )

    ap.add_argument(
        "--carryover-conf-threshold",
        type=float,
        default=0.115,
        help="Only carry over previous prediction where confidence >= threshold; set <0 to disable.",
    )
    ap.add_argument(
        "--reset-every",
        type=int,
        default=12,
        help="Reset carryover to start-modern-lc every N steps; 0 disables.",
    )

    ap.add_argument("--w-neighbor", type=float, default=0.55)
    ap.add_argument("--w-climate", type=float, default=0.25)
    ap.add_argument("--w-prior", type=float, default=0.05)
    ap.add_argument("--w-modern-lc", type=float, default=0.10)
    ap.add_argument("--w-modern-static", type=float, default=0.05)
    ap.add_argument("--fuse-w-unet", type=float, default=0.60)
    ap.add_argument("--fuse-w-prop", type=float, default=0.40)
    ap.add_argument("--fuse-unet-conf-threshold", type=float, default=0.0)
    ap.add_argument("--fuse-prop-conf-threshold", type=float, default=0.0)
    ap.add_argument(
        "--diag-csv",
        type=Path,
        default=PROJECT_ROOT / "output" / "chain_diagnostics.csv",
        help="Optional diagnostics CSV written after chain run.",
    )

    args = ap.parse_args()

    w_sum = args.w_neighbor + args.w_climate + args.w_prior + args.w_modern_lc + args.w_modern_static
    if not np.isclose(w_sum, 1.0):
        print(f"[warning] weights sum to {w_sum:.2f}, not 1.0")

    years = _parse_years(args.years)
    years = _sort_years(years, ascending=not args.descending)
    if not years:
        raise RuntimeError(f"No timeslices found in {PALEO_ROOT}")

    print(f"[info] years={years}")
    print(
        f"[info] weights: neighbor={args.w_neighbor:.2f}, climate={args.w_climate:.2f}, "
        f"prior={args.w_prior:.2f}, modern_lc={args.w_modern_lc:.2f}, modern_static={args.w_modern_static:.2f}"
    )

    print(
        f"[info] robust: carryover_conf_threshold={args.carryover_conf_threshold:.2f}, "
        f"reset_every={args.reset_every}, assign_decay={args.assign_threshold_decay:.3f}, "
        f"min_assign={args.min_assign_threshold:.2f}"
    )
    print(
        f"[info] iterative: iter_decay={args.iter_assign_decay:.3f}, "
        f"iter_min_assign={args.iter_min_assign_threshold:.2f}, "
        f"target_new_per_iter={args.target_new_per_iter}, "
        f"min_frontier_support={args.min_frontier_support:.3f}, "
        f"max_new_per_iter={args.max_new_per_iter}, "
        f"min_new_per_iter={args.min_new_per_iter}, "
        f"early_stop_patience={args.early_stop_patience}, "
        f"min_iters_before_early_stop={args.min_iters_before_early_stop}"
    )
    print(
        f"[info] neighborhood: radius_start={args.neighbor_radius_start}, "
        f"radius_end={args.neighbor_radius_end}, anneal_iters={args.neighbor_radius_anneal_iters}, "
        f"distance_weighted={args.neighbor_distance_weighted}"
    )
    if args.unet_dir is not None:
        print(
            f"[info] hybrid: unet_dir={args.unet_dir}, hybrid_out_dir={args.hybrid_out_dir}, "
            f"fuse_w_unet={args.fuse_w_unet:.2f}, fuse_w_prop={args.fuse_w_prop:.2f}, "
            f"u_thr={args.fuse_unet_conf_threshold:.3f}, p_thr={args.fuse_prop_conf_threshold:.3f}"
        )

    with rio.open(args.start_modern_lc_tif) as M0:
        start_modern_lc = M0.read(1).astype(np.uint8)
    with rio.open(args.modern_static_lc_tif) as Ms:
        modern_static_lc = Ms.read(1).astype(np.uint8)
    with rio.open(args.sea_mask_tif) as Ss:
        land_mask = Ss.read(1) == 0
    land_n = int(land_mask.sum())

    current_modern_lc = start_modern_lc.copy()
    diag_rows: list[dict[str, float | int | str]] = []

    for i, year in enumerate(years):
        out_tif = args.out_dir / args.out_name_template.format(year=year)
        out_conf_tif = None
        if args.write_conf:
            out_conf_tif = args.out_dir / args.conf_name_template.format(year=year)

        step_assign_threshold = max(
            args.min_assign_threshold,
            args.assign_threshold * (args.assign_threshold_decay ** i),
        )

        print(
            f"[run {i+1}/{len(years)}] year={year} "
            f"assign_threshold={step_assign_threshold:.3f}"
        )
        pred_code, conf, run_diag = _run_one(
            year=year,
            input_tif=args.input_tif,
            sea_mask_tif=args.sea_mask_tif,
            modern_lc=current_modern_lc,
            modern_static_lc=modern_static_lc,
            out_tif=out_tif,
            out_conf_tif=out_conf_tif,
            seed_confidence=args.seed_confidence,
            w_neighbor=args.w_neighbor,
            w_climate=args.w_climate,
            w_prior=args.w_prior,
            w_modern_lc=args.w_modern_lc,
            w_modern_static=args.w_modern_static,
            max_iter=args.max_iter,
            assign_threshold=step_assign_threshold,
            iter_assign_decay=args.iter_assign_decay,
            iter_min_assign_threshold=args.iter_min_assign_threshold,
            target_new_per_iter=args.target_new_per_iter,
            min_frontier_support=args.min_frontier_support,
            max_new_per_iter=args.max_new_per_iter,
            min_new_per_iter=args.min_new_per_iter,
            early_stop_patience=args.early_stop_patience,
            min_iters_before_early_stop=args.min_iters_before_early_stop,
            neighbor_radius_start=args.neighbor_radius_start,
            neighbor_radius_end=args.neighbor_radius_end,
            neighbor_radius_anneal_iters=args.neighbor_radius_anneal_iters,
            neighbor_distance_weighted=args.neighbor_distance_weighted,
        )

        if args.carryover_conf_threshold >= 0.0:
            # Carry over only high-confidence predictions; fallback to start raster elsewhere.
            carry_mask = (conf >= args.carryover_conf_threshold) & land_mask
            current_modern_lc = np.where(
                carry_mask,
                pred_code,
                start_modern_lc,
            ).astype(np.uint8)
            carry_count = int(carry_mask.sum())
        else:
            current_modern_lc = pred_code.astype(np.uint8)
            carry_count = int((land_mask & (pred_code != 255)).sum())

        carry_pct = float(carry_count / land_n) if land_n > 0 else 0.0

        if args.reset_every > 0 and (i + 1) % args.reset_every == 0:
            current_modern_lc = start_modern_lc.copy()
            print(f"[reset] step={i+1} -> carryover reset to start-modern-lc")

        hybrid_diag = None
        if args.unet_dir is not None:
            hybrid_diag = _fuse_with_unet(
                year=year,
                prop_pred=pred_code,
                prop_conf=conf,
                sea_mask_tif=args.sea_mask_tif,
                unet_dir=args.unet_dir,
                hybrid_out_dir=args.hybrid_out_dir,
                fuse_w_unet=args.fuse_w_unet,
                fuse_w_prop=args.fuse_w_prop,
                fuse_unet_conf_threshold=args.fuse_unet_conf_threshold,
                fuse_prop_conf_threshold=args.fuse_prop_conf_threshold,
                write_hybrid_conf=args.write_hybrid_conf,
            )

        valid_land = int(run_diag["prop_valid_land"])
        iter_pct = float(run_diag["prop_iter"] / valid_land) if valid_land > 0 else 0.0
        fallback_pct = float(run_diag["prop_fallback"] / valid_land) if valid_land > 0 else 0.0
        print(
            f"[diag][{year}] carryover_pct={carry_pct*100.0:.2f}, "
            f"iter_pct={iter_pct*100.0:.2f}, fallback_pct={fallback_pct*100.0:.2f}"
        )

        row: dict[str, float | int | str] = {
            "year": year,
            "accuracy": float(run_diag["accuracy"]),
            "n_valid": int(run_diag["n_valid"]),
            "n_correct": int(run_diag["n_correct"]),
            "prop_valid_land": int(run_diag["prop_valid_land"]),
            "prop_seed": int(run_diag["prop_seed"]),
            "prop_iter": int(run_diag["prop_iter"]),
            "prop_fallback": int(run_diag["prop_fallback"]),
            "iter_pct": iter_pct,
            "fallback_pct": fallback_pct,
            "carryover_count": carry_count,
            "carryover_pct": carry_pct,
        }
        if hybrid_diag is not None:
            row["hybrid_override_count"] = int(hybrid_diag["override_count"])
            row["hybrid_override_eval_n"] = int(hybrid_diag["override_eval_n"])
            row["hybrid_override_pct"] = float(hybrid_diag["override_ratio"])
            row["hybrid_accuracy"] = float(hybrid_diag["hybrid_acc"])
        diag_rows.append(row)

    if args.diag_csv is not None and diag_rows:
        args.diag_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: list[str] = []
        for r in diag_rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(args.diag_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(diag_rows)
        print(f"[ok] wrote diagnostics csv: {args.diag_csv}")

    print("[done] chain propagation completed")


if __name__ == "__main__":
    main()
