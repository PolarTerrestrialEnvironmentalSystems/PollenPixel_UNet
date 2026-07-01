#!/usr/bin/env python3
"""Per-class confidence analysis for predicted timeslice TIFFs.

For each timeslice:
  - Loads predicted.tif, confidence.tif, and the corresponding vote_counts.tif
  - Evaluates on all observed land pixels (same mask as evaluate_timeslice_accuracy.py)
  - Per class: accuracy, mean confidence when correct, mean confidence when wrong
  - Outputs:
      1. CSV with per-class per-timeslice stats
      2. Optional spatial GeoTIFF: confidence map colored by correct/incorrect
         (Band 1 = confidence 0..1, Band 2 = correct flag 0/1, Band 3 = observed flag)

Usage:
    python tools/analyze_confidence.py \\
        --output-dir /path/to/outputs_timeslices_2505 \\
        --years 1000 2000 8000 \\
        --save-spatial-tif          # optional: write per-year spatial TIFFs

    # Analyze all available years:
    python tools/analyze_confidence.py --output-dir /path/to/outputs2
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.enums import Resampling

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import PALEO_ROOT, SEA_MASK_TIF
from utils.dist_matrix import load_band_mapping

YEAR_RE = re.compile(r"landcover_LCov(-?\d+)_predicted\.tif$")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def detect_obs_polarity(obs: np.ndarray, has_votes: np.ndarray) -> np.ndarray:
    """Return boolean mask with correct obs polarity (same logic as eval script)."""
    obs_a = obs > 0
    obs_b = obs == 0
    ov_a = int((obs_a & has_votes).sum())
    ov_b = int((obs_b & has_votes).sum())
    return obs_a if ov_a >= ov_b else obs_b


def list_predicted_tifs(output_dir: Path) -> list[tuple[int, Path]]:
    tifs = []
    for p in sorted(output_dir.glob("landcover_LCov*_predicted.tif")):
        m = YEAR_RE.search(p.name)
        if m:
            tifs.append((int(m.group(1)), p))
    tifs.sort(key=lambda t: t[0])
    return tifs


# ---------------------------------------------------------------------------
# core per-timeslice analysis
# ---------------------------------------------------------------------------

def analyze_one_timeslice(
    year: int,
    pred_tif: Path,
    conf_tif: Path,
    output_dir: Path,
    save_spatial: bool = False,
) -> list[dict]:
    """Returns list of per-class stat dicts for this timeslice."""
    label_tif = PALEO_ROOT / f"LCov_{year}" / "vote_counts.tif"
    band_csv  = PALEO_ROOT / f"LCov_{year}" / "band_classes.csv"

    if not label_tif.exists():
        print(f"  [skip] {year} BP — vote_counts.tif not found")
        return []
    if not conf_tif.exists():
        print(f"  [skip] {year} BP — confidence.tif not found at {conf_tif}")
        return []

    classes     = load_band_mapping(str(band_csv))
    class_codes = np.array([int(c) for c in classes], dtype=np.int32)
    n_classes   = len(class_codes)
    code_to_idx = {c: i for i, c in enumerate(class_codes)}

    # ------ load full rasters ------
    with rio.open(pred_tif) as P:
        pred      = P.read(1).astype(np.int32)
        pred_nd   = P.nodata
        transform = P.transform
        crs       = P.crs
        profile   = P.profile.copy()
        raster_h, raster_w = P.height, P.width

    with rio.open(conf_tif) as C:
        conf    = C.read(1).astype(np.float32)
        conf_nd = C.nodata   # typically -1.0

    with rio.open(label_tif) as L:
        votes = L.read(indexes=range(1, n_classes + 1)).astype(np.float32)  # [C,H,W]
        obs   = L.read(n_classes + 1)

    with rio.open(SEA_MASK_TIF) as S:
        sea = S.read(1)

    # ------ build eval mask (same as evaluate_timeslice_accuracy.py) ------
    has_votes  = votes.sum(axis=0) > 0
    obs_ok     = detect_obs_polarity(obs, has_votes)
    land       = sea == 0
    pred_valid = (pred != int(pred_nd)) if pred_nd is not None else np.ones_like(pred, dtype=bool)
    conf_valid = (conf != conf_nd) if conf_nd is not None else np.ones_like(conf, dtype=bool)

    eval_mask  = obs_ok & land & pred_valid & conf_valid & has_votes  # [H,W]

    # ------ ground-truth class per pixel ------
    tgt_idx  = votes.argmax(axis=0).astype(np.int32)   # [H,W]
    tgt_code = class_codes[tgt_idx]                     # [H,W] as int32

    # ------ per-class stats ------
    # We use masked arrays for memory efficiency; class_codes can be up to ~200 values.
    stats_per_class: dict[int, dict] = {}

    flat_pred = pred[eval_mask]
    flat_tgt  = tgt_code[eval_mask]
    flat_conf = conf[eval_mask]
    flat_correct = (flat_pred == flat_tgt)

    # All class codes that appear as predicted OR as true label
    all_codes = set(np.unique(flat_pred).tolist()) | set(np.unique(flat_tgt).tolist())

    for code in sorted(all_codes):
        # pixels where this class was the TRUE label
        is_true = flat_tgt == code
        n_true  = int(is_true.sum())

        # pixels where this class was PREDICTED
        is_pred = flat_pred == code
        n_pred  = int(is_pred.sum())

        # correct when this is the true class
        n_correct = int((is_true & flat_correct).sum())
        n_wrong   = int((is_true & ~flat_correct).sum())
        accuracy  = n_correct / n_true if n_true > 0 else float("nan")

        # mean confidence on TRUE-label pixels
        conf_when_correct = float(np.mean(flat_conf[is_true & flat_correct])) if (is_true & flat_correct).any() else float("nan")
        conf_when_wrong   = float(np.mean(flat_conf[is_true & ~flat_correct])) if (is_true & ~flat_correct).any() else float("nan")

        # mean confidence when this class is PREDICTED (regardless of correctness)
        conf_predicted_correct = float(np.mean(flat_conf[is_pred & flat_correct])) if (is_pred & flat_correct).any() else float("nan")
        conf_predicted_wrong   = float(np.mean(flat_conf[is_pred & ~flat_correct])) if (is_pred & ~flat_correct).any() else float("nan")

        # fraction of true-label pixels that were predicted as this class
        recall = n_correct / n_true if n_true > 0 else float("nan")
        # fraction of predicted pixels that are correct
        precision = n_correct / n_pred if n_pred > 0 else float("nan")

        stats_per_class[code] = {
            "year":                    year,
            "class_code":              code,
            "n_true_pixels":           n_true,
            "n_predicted_pixels":      n_pred,
            "n_correct":               n_correct,
            "accuracy_recall":         round(accuracy, 4),
            "precision":               round(precision, 4) if not np.isnan(precision) else float("nan"),
            "conf_correct_mean":       round(conf_when_correct, 4) if not np.isnan(conf_when_correct) else float("nan"),
            "conf_wrong_mean":         round(conf_when_wrong, 4) if not np.isnan(conf_when_wrong) else float("nan"),
            "conf_pred_correct_mean":  round(conf_predicted_correct, 4) if not np.isnan(conf_predicted_correct) else float("nan"),
            "conf_pred_wrong_mean":    round(conf_predicted_wrong, 4) if not np.isnan(conf_predicted_wrong) else float("nan"),
            "conf_gap":                round(conf_when_correct - conf_when_wrong, 4) if not (np.isnan(conf_when_correct) or np.isnan(conf_when_wrong)) else float("nan"),
        }

    total_correct = int(flat_correct.sum())
    total_eval    = int(eval_mask.sum())
    overall_acc   = total_correct / total_eval if total_eval > 0 else 0.0

    print(f"  {year:>6} BP | n_eval={total_eval:>8,} | accuracy={overall_acc*100:.2f}% | "
          f"mean_conf_correct={np.mean(flat_conf[flat_correct]):.3f} | "
          f"mean_conf_wrong={np.mean(flat_conf[~flat_correct]):.3f}")

    # ------ optional spatial GeoTIFF ------
    if save_spatial:
        out_path = output_dir / f"landcover_LCov{year}_conf_analysis.tif"
        spatial_profile = {
            "driver":    "GTiff",
            "dtype":     "float32",
            "width":     raster_w,
            "height":    raster_h,
            "count":     3,
            "crs":       crs,
            "transform": transform,
            "nodata":    -1.0,
            "compress":  "lzw",
        }
        # Band 1: confidence (0..1, nodata=-1 outside eval mask)
        # Band 2: correct flag (1.0=correct, 0.0=wrong, nodata=-1 outside eval mask)
        # Band 3: eval mask (1.0=observed land pixel, 0.0=not evaluated)
        b1 = np.full((raster_h, raster_w), -1.0, dtype=np.float32)
        b2 = np.full((raster_h, raster_w), -1.0, dtype=np.float32)
        b3 = eval_mask.astype(np.float32)

        b1[eval_mask] = conf[eval_mask]
        b2[eval_mask] = (pred[eval_mask] == tgt_code[eval_mask]).astype(np.float32)

        with rio.open(out_path, "w", **spatial_profile) as dst:
            dst.write(b1, 1)
            dst.write(b2, 2)
            dst.write(b3, 3)
            dst.update_tags(
                BAND1="confidence (max-softmax per pixel, 0..1)",
                BAND2="correct_flag (1=correct, 0=wrong, -1=nodata)",
                BAND3="eval_mask (1=observed land pixel)",
            )
        print(f"    ↳ Spatial map: {out_path.name}")

    return list(stats_per_class.values())


# ---------------------------------------------------------------------------
# overall summary + calibration
# ---------------------------------------------------------------------------

def print_class_summary(all_rows: list[dict], top_n: int = 20) -> None:
    """Print aggregated per-class stats across all timeslices."""
    from collections import defaultdict

    agg: dict[int, dict] = defaultdict(lambda: {
        "n_true": 0, "n_correct": 0,
        "sum_conf_correct": 0.0, "count_conf_correct": 0,
        "sum_conf_wrong": 0.0,   "count_conf_wrong": 0,
    })
    for row in all_rows:
        c = row["class_code"]
        agg[c]["n_true"]    += row["n_true_pixels"]
        agg[c]["n_correct"] += row["n_correct"]
        if not np.isnan(row["conf_correct_mean"]) and row["n_correct"] > 0:
            agg[c]["sum_conf_correct"]  += row["conf_correct_mean"] * row["n_correct"]
            agg[c]["count_conf_correct"] += row["n_correct"]
        n_wrong = row["n_true_pixels"] - row["n_correct"]
        if not np.isnan(row["conf_wrong_mean"]) and n_wrong > 0:
            agg[c]["sum_conf_wrong"]  += row["conf_wrong_mean"] * n_wrong
            agg[c]["count_conf_wrong"] += n_wrong

    results = []
    for code, d in agg.items():
        acc = d["n_correct"] / d["n_true"] if d["n_true"] > 0 else float("nan")
        cc  = d["sum_conf_correct"] / d["count_conf_correct"] if d["count_conf_correct"] > 0 else float("nan")
        cw  = d["sum_conf_wrong"]   / d["count_conf_wrong"]   if d["count_conf_wrong"] > 0 else float("nan")
        gap = (cc - cw) if not (np.isnan(cc) or np.isnan(cw)) else float("nan")
        results.append((code, d["n_true"], d["n_correct"], acc, cc, cw, gap))

    results.sort(key=lambda r: r[3] if not np.isnan(r[3]) else -1)

    print(f"\n{'─'*90}")
    print(f"  {'Class':>6}  {'N_true':>9}  {'Acc%':>7}  "
          f"{'Conf_correct':>13}  {'Conf_wrong':>11}  {'Gap(↑good)':>11}")
    print(f"{'─'*90}")
    shown = 0
    for code, ntrue, ncorr, acc, cc, cw, gap in results:
        if ntrue < 100:
            continue  # skip negligible classes
        acc_s = f"{acc*100:6.1f}%" if not np.isnan(acc) else "   n/a "
        cc_s  = f"{cc:.3f}" if not np.isnan(cc) else "  n/a "
        cw_s  = f"{cw:.3f}" if not np.isnan(cw) else "  n/a "
        gp_s  = f"{gap:+.3f}" if not np.isnan(gap) else "  n/a "
        print(f"  {code:>6}  {ntrue:>9,}  {acc_s}  {cc_s:>13}  {cw_s:>11}  {gp_s:>11}")
        shown += 1
        if shown >= top_n:
            break
    print(f"{'─'*90}")

    # Calibration check: are high-confidence predictions actually more accurate?
    print("\n  Calibration check (all classes, all years):")
    conf_bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.01)]
    print(f"  {'Confidence':>22}  {'N pixels':>10}  {'Accuracy':>10}")
    for lo, hi in conf_bins:
        n = sum(r["n_true_pixels"] for r in all_rows
                if not np.isnan(r["conf_correct_mean"])
                and lo <= r["conf_correct_mean"] < hi)
        # approximate: weight accuracy by n_correct/n_true in each bin
        nc = sum(r["n_correct"] for r in all_rows
                 if not np.isnan(r["conf_correct_mean"])
                 and lo <= r["conf_correct_mean"] < hi)
        acc = nc / n if n > 0 else float("nan")
        print(f"  [{lo:.2f} – {hi:.2f})              {n:>10,}  {acc*100:>9.1f}%")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Confidence analysis for predicted timeslice TIFFs")
    ap.add_argument("--output-dir", required=True, type=Path,
                    help="Directory with landcover_LCov{year}_predicted.tif and _confidence.tif")
    ap.add_argument("--years", nargs="*", type=int, default=None,
                    help="Which years to analyze. Default: all available in output-dir")
    ap.add_argument("--save-spatial-tif", action="store_true",
                    help="Write per-year spatial analysis GeoTIFF (conf + correct flag)")
    ap.add_argument("--out-csv", type=Path, default=None,
                    help="Output CSV path. Default: <output-dir>/confidence_analysis.csv")
    ap.add_argument("--top-n", type=int, default=30,
                    help="Number of classes to show in summary table (sorted by accuracy)")
    args = ap.parse_args()

    output_dir = args.output_dir
    if not output_dir.exists():
        sys.exit(f"ERROR: output-dir does not exist: {output_dir}")

    # discover years
    available = list_predicted_tifs(output_dir)
    if not available:
        sys.exit(f"ERROR: No landcover_LCov*_predicted.tif found in {output_dir}")

    if args.years:
        year_set = set(args.years)
        pairs = [(y, p) for y, p in available if y in year_set]
        missing = year_set - {y for y, _ in pairs}
        if missing:
            print(f"WARNING: years not found in output-dir: {sorted(missing)}")
    else:
        pairs = available

    print(f"Analyzing {len(pairs)} timeslice(s) in {output_dir}")
    print(f"{'─'*70}")
    print(f"  {'Year':>6}  {'n_eval':>8}  {'accuracy':>10}  {'conf_correct':>13}  {'conf_wrong':>11}")
    print(f"{'─'*70}")

    all_rows: list[dict] = []
    for year, pred_tif in pairs:
        conf_tif = output_dir / f"landcover_LCov{year}_confidence.tif"
        rows = analyze_one_timeslice(
            year=year,
            pred_tif=pred_tif,
            conf_tif=conf_tif,
            output_dir=output_dir,
            save_spatial=args.save_spatial_tif,
        )
        all_rows.extend(rows)

    if not all_rows:
        print("No data to write.")
        return

    # write CSV
    out_csv = args.out_csv or (output_dir / "confidence_analysis.csv")
    fieldnames = [
        "year", "class_code",
        "n_true_pixels", "n_predicted_pixels", "n_correct",
        "accuracy_recall", "precision",
        "conf_correct_mean", "conf_wrong_mean",
        "conf_pred_correct_mean", "conf_pred_wrong_mean",
        "conf_gap",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nCSV gespeichert: {out_csv}")

    # summary table
    print_class_summary(all_rows, top_n=args.top_n)


if __name__ == "__main__":
    main()
