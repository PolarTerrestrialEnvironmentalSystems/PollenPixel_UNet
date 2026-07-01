#!/usr/bin/env python3
"""Evaluate per-timeslice prediction accuracy for all available predicted TIFFs.

Accuracy definition (matches training masking logic closely):
- target class = dominant class in vote_counts (argmax over class vote bands)
- valid pixels = observed pixels (auto-detected obs-mask polarity) AND land pixels
- compare predicted class-code TIFF vs target class-code

Outputs:
- CSV with one row per timeslice (year, accuracy, n_valid, etc.)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio as rio

# Ensure project root is importable when this file is run as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import PALEO_ROOT, SEA_MASK_TIF
from utils.dist_matrix import load_band_mapping

YEAR_RE = re.compile(r"landcover_LCov(-?\d+)_predicted\.tif$")


def parse_year(path: Path) -> int | None:
    m = YEAR_RE.search(path.name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def build_fixed_eval_mask(paleo_root: Path, sea_mask_tif: Path, fixed_year: int) -> np.ndarray:
    """Build a constant geo-subset mask from one reference year (obs & land & has_votes)."""
    label_tif = paleo_root / f"LCov_{fixed_year}" / "vote_counts.tif"
    band_csv = paleo_root / f"LCov_{fixed_year}" / "band_classes.csv"
    if not label_tif.exists() or not band_csv.exists():
        raise FileNotFoundError(f"Fixed year inputs missing for {fixed_year}")

    classes = load_band_mapping(str(band_csv))
    n_classes = len(classes)

    with rio.open(label_tif) as L, rio.open(sea_mask_tif) as S:
        obs = L.read(n_classes + 1)
        votes = L.read(indexes=range(1, n_classes + 1)).astype(np.float32)
        sea = S.read(1)
        has_votes = votes.sum(axis=0) > 0
        obs_a = obs > 0
        obs_b = obs == 0
        overlap_a = int((obs_a & has_votes).sum())
        overlap_b = int((obs_b & has_votes).sum())
        obs_ok = obs_a if overlap_a >= overlap_b else obs_b
        land = sea == 0
        fixed = obs_ok & land & has_votes
        return fixed


def evaluate_one_timeslice(
    pred_tif: Path,
    paleo_root: Path,
    sea_mask_tif: Path,
    fixed_mask: np.ndarray | None = None,
    return_confusion: bool = False,
) -> dict:
    year = parse_year(pred_tif)
    if year is None:
        return {
            "year": np.nan,
            "pred_tif": pred_tif.name,
            "status": "skipped_bad_name",
        }

    label_tif = paleo_root / f"LCov_{year}" / "vote_counts.tif"
    band_csv = paleo_root / f"LCov_{year}" / "band_classes.csv"

    if not label_tif.exists() or not band_csv.exists():
        return {
            "year": year,
            "pred_tif": pred_tif.name,
            "status": "missing_label_or_bandcsv",
        }

    classes = load_band_mapping(str(band_csv))
    class_codes = np.array([int(c) for c in classes], dtype=np.uint8)
    n_classes = len(class_codes)

    with rio.open(pred_tif) as P, rio.open(label_tif) as L, rio.open(sea_mask_tif) as S:
        # shape safety
        if (P.width, P.height) != (L.width, L.height) or (P.width, P.height) != (S.width, S.height):
            return {
                "year": year,
                "pred_tif": pred_tif.name,
                "status": "shape_mismatch",
                "pred_shape": f"{P.height}x{P.width}",
                "label_shape": f"{L.height}x{L.width}",
                "sea_shape": f"{S.height}x{S.width}",
            }

        # First pass: determine obs-mask polarity using overlap with has_votes.
        overlap_a = 0  # obs > 0
        overlap_b = 0  # obs == 0

        # Also accumulate accuracy for both mask interpretations in one pass.
        correct_a = 0
        total_a = 0
        correct_b = 0
        total_b = 0

        # per-class distribution on eval mask
        counts_a: dict[int, int] = {}
        counts_b: dict[int, int] = {}

        # fixed subset metrics
        fixed_total = 0
        fixed_correct = 0

        # confusion accumulators for both possible obs polarities
        conf_a: dict[tuple[int, int], int] = {}
        conf_b: dict[tuple[int, int], int] = {}

        pred_nodata = P.nodata

        for _, win in P.block_windows(1):
            pred = P.read(1, window=win)
            votes = L.read(indexes=range(1, n_classes + 1), window=win).astype(np.float32)
            obs = L.read(n_classes + 1, window=win)
            sea = S.read(1, window=win)

            has_votes = votes.sum(axis=0) > 0
            obs_a = obs > 0
            obs_b = obs == 0
            land = sea == 0

            overlap_a += int((obs_a & has_votes).sum())
            overlap_b += int((obs_b & has_votes).sum())

            tgt_idx = votes.argmax(axis=0)
            tgt_code = class_codes[tgt_idx]

            if pred_nodata is None:
                pred_valid = np.ones(pred.shape, dtype=bool)
            else:
                pred_valid = pred != pred_nodata

            mask_a = obs_a & land & pred_valid
            mask_b = obs_b & land & pred_valid

            total_a += int(mask_a.sum())
            total_b += int(mask_b.sum())
            correct_a += int(((pred == tgt_code) & mask_a).sum())
            correct_b += int(((pred == tgt_code) & mask_b).sum())

            for code in np.unique(pred[mask_a]):
                counts_a[int(code)] = counts_a.get(int(code), 0) + int((pred[mask_a] == code).sum())
            for code in np.unique(pred[mask_b]):
                counts_b[int(code)] = counts_b.get(int(code), 0) + int((pred[mask_b] == code).sum())

            # confusion updates (rows=target, cols=prediction)
            if mask_a.any():
                ta = tgt_code[mask_a].astype(np.int32)
                pa = pred[mask_a].astype(np.int32)
                enc = ta * 1000 + pa
                u, c = np.unique(enc, return_counts=True)
                for e, n in zip(u, c):
                    t = int(e // 1000)
                    p = int(e % 1000)
                    conf_a[(t, p)] = conf_a.get((t, p), 0) + int(n)
            if mask_b.any():
                tb = tgt_code[mask_b].astype(np.int32)
                pb = pred[mask_b].astype(np.int32)
                enc = tb * 1000 + pb
                u, c = np.unique(enc, return_counts=True)
                for e, n in zip(u, c):
                    t = int(e // 1000)
                    p = int(e % 1000)
                    conf_b[(t, p)] = conf_b.get((t, p), 0) + int(n)

            if fixed_mask is not None:
                r0, c0 = int(win.row_off), int(win.col_off)
                r1, c1 = r0 + int(win.height), c0 + int(win.width)
                fm = fixed_mask[r0:r1, c0:c1] & pred_valid & has_votes
                fixed_total += int(fm.sum())
                fixed_correct += int(((pred == tgt_code) & fm).sum())

        use_a = overlap_a >= overlap_b
        total = total_a if use_a else total_b
        correct = correct_a if use_a else correct_b
        acc = float(correct / total) if total > 0 else np.nan
        chosen_counts = counts_a if use_a else counts_b
        dist_pct = {}
        if total > 0:
            dist_pct = {k: float(100.0 * v / total) for k, v in chosen_counts.items()}

        conf_used = conf_a if use_a else conf_b

        fixed_acc = float(fixed_correct / fixed_total) if fixed_total > 0 else np.nan

        out = {
            "year": year,
            "pred_tif": pred_tif.name,
            "status": "ok",
            "obs_mask_polarity": ">0" if use_a else "==0",
            "overlap_a": overlap_a,
            "overlap_b": overlap_b,
            "n_valid_pixels": total,
            "n_correct": correct,
            "accuracy": acc,
            "accuracy_pct": float(acc * 100.0) if np.isfinite(acc) else np.nan,
            "fixed_n_valid": fixed_total,
            "fixed_n_correct": fixed_correct,
            "fixed_accuracy_pct": float(fixed_acc * 100.0) if np.isfinite(fixed_acc) else np.nan,
            "class_dist_pct_json": json.dumps(dist_pct, sort_keys=True),
        }
        if return_confusion:
            out["_confusion_pairs"] = conf_used
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate all predicted timeslices and write accuracy CSV")
    ap.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs"),
        help="Directory containing landcover_LCov*_predicted.tif",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/timeslice_accuracy.csv"),
        help="Output CSV path",
    )
    ap.add_argument("--min-year", type=int, default=None, help="Optional minimum year filter")
    ap.add_argument("--max-year", type=int, default=None, help="Optional maximum year filter")
    ap.add_argument("--fixed-subset-year", type=int, default=None, help="Use constant geo-subset mask from this year")
    ap.add_argument(
        "--trend-out-csv",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/timeslice_class_trends.csv"),
        help="Per-class trend output CSV",
    )
    ap.add_argument(
        "--alarm-out-txt",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/timeslice_trend_alarms.txt"),
        help="Alarm text file for abrupt per-class changes",
    )
    ap.add_argument(
        "--alarm-threshold-pp",
        type=float,
        default=8.0,
        help="Raise alarm when per-class share change exceeds threshold percentage points",
    )
    ap.add_argument(
        "--out-confusion-csv",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/timeslice_confusion_matrix.csv"),
        help="Output CSV path for aggregated confusion matrix (rows=target, cols=pred)",
    )
    ap.add_argument(
        "--out-confusion-txt",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/timeslice_confusion_matrix.txt"),
        help="Human-readable confusion matrix summary",
    )
    ap.add_argument(
        "--show-confusion",
        action="store_true",
        help="Print confusion matrix preview to terminal at end",
    )
    args = ap.parse_args()

    fixed_mask = None
    if args.fixed_subset_year is not None:
        fixed_mask = build_fixed_eval_mask(PALEO_ROOT, SEA_MASK_TIF, args.fixed_subset_year)
        print(f"Fixed subset enabled from year {args.fixed_subset_year}: {int(fixed_mask.sum()):,} pixels")

    pred_files = sorted(args.outputs_dir.glob("landcover_LCov*_predicted.tif"))
    items: list[tuple[int, Path]] = []
    for p in pred_files:
        y = parse_year(p)
        if y is None:
            continue
        if args.min_year is not None and y < args.min_year:
            continue
        if args.max_year is not None and y > args.max_year:
            continue
        items.append((y, p))

    items.sort(key=lambda t: t[0])

    if not items:
        raise SystemExit("No predicted TIFFs found for the selected range.")

    rows = []
    confusion_global: dict[tuple[int, int], int] = {}
    print(f"Evaluating {len(items)} timeslices...")
    for i, (year, p) in enumerate(items, start=1):
        r = evaluate_one_timeslice(
            p,
            PALEO_ROOT,
            SEA_MASK_TIF,
            fixed_mask=fixed_mask,
            return_confusion=True,
        )
        conf_pairs = r.pop("_confusion_pairs", None)
        if conf_pairs:
            for k, v in conf_pairs.items():
                confusion_global[k] = confusion_global.get(k, 0) + int(v)
        rows.append(r)
        if r.get("status") == "ok":
            print(
                f"[{i:3d}/{len(items)}] LCov_{year}: "
                f"acc={r['accuracy_pct']:.2f}%  valid={r['n_valid_pixels']:,}  fixed={r['fixed_accuracy_pct']:.2f}%"
            )
        else:
            print(f"[{i:3d}/{len(items)}] LCov_{year}: {r.get('status')}")

    df = pd.DataFrame(rows).sort_values(by=["year"], na_position="last")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    ok = df[df["status"] == "ok"].copy()
    print("\n=== summary ===")
    print(f"rows total: {len(df)}")
    print(f"rows ok:    {len(ok)}")
    if len(ok):
        print(f"mean acc:   {ok['accuracy_pct'].mean():.2f}%")
        print(f"median acc: {ok['accuracy_pct'].median():.2f}%")
        if ok['fixed_accuracy_pct'].notna().any():
            print(f"mean fixed: {ok['fixed_accuracy_pct'].dropna().mean():.2f}%")
        best = ok.nlargest(3, "accuracy_pct")[["year", "accuracy_pct"]]
        worst = ok.nsmallest(3, "accuracy_pct")[["year", "accuracy_pct"]]
        print("best 3:")
        print(best.to_string(index=False))
        print("worst 3:")
        print(worst.to_string(index=False))

    # Build per-class trend table + alarms
    trend_rows = []
    for _, r in ok.iterrows():
        dist = json.loads(r.get("class_dist_pct_json", "{}"))
        for cls, pct in dist.items():
            trend_rows.append({"year": int(r["year"]), "class_code": int(cls), "share_pct": float(pct)})

    trend_df = pd.DataFrame(trend_rows)
    if len(trend_df):
        trend_df = trend_df.sort_values(["class_code", "year"])
        trend_df["delta_pp"] = trend_df.groupby("class_code")["share_pct"].diff()
        args.trend_out_csv.parent.mkdir(parents=True, exist_ok=True)
        trend_df.to_csv(args.trend_out_csv, index=False)

        alarms = trend_df[trend_df["delta_pp"].abs() >= args.alarm_threshold_pp].copy()
        args.alarm_out_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(args.alarm_out_txt, "w", encoding="utf-8") as f:
            f.write(f"threshold_pp={args.alarm_threshold_pp}\n")
            if len(alarms) == 0:
                f.write("no alarms\n")
            else:
                for _, a in alarms.iterrows():
                    f.write(
                        f"year={int(a['year'])} class={int(a['class_code'])} "
                        f"delta_pp={a['delta_pp']:.2f} share={a['share_pct']:.2f}\n"
                    )
    print(f"\nWrote: {args.out_csv}")
    if len(trend_rows):
        print(f"Wrote: {args.trend_out_csv}")
        print(f"Wrote: {args.alarm_out_txt}")

    # Save confusion matrix
    if confusion_global:
        class_codes = sorted(set([k[0] for k in confusion_global.keys()] + [k[1] for k in confusion_global.keys()]))
        cm = np.zeros((len(class_codes), len(class_codes)), dtype=np.int64)
        idx = {c: i for i, c in enumerate(class_codes)}
        for (t, p), n in confusion_global.items():
            cm[idx[t], idx[p]] += int(n)

        cm_df = pd.DataFrame(cm, index=class_codes, columns=class_codes)
        cm_df.index.name = "target_class"
        args.out_confusion_csv.parent.mkdir(parents=True, exist_ok=True)
        cm_df.to_csv(args.out_confusion_csv)

        total = cm.sum()
        diag = np.trace(cm)
        with open(args.out_confusion_txt, "w", encoding="utf-8") as f:
            f.write(f"classes={class_codes}\n")
            f.write(f"total_pixels={int(total)}\n")
            f.write(f"diag_correct={int(diag)}\n")
            f.write(f"overall_acc_pct={100.0*diag/max(1,total):.4f}\n")
            f.write("\nTop off-diagonal confusions (target->pred):\n")
            off = []
            for i, t in enumerate(class_codes):
                for j, p in enumerate(class_codes):
                    if i == j:
                        continue
                    if cm[i, j] > 0:
                        off.append((int(cm[i, j]), t, p))
            off.sort(reverse=True)
            for n, t, p in off[:25]:
                f.write(f"{t}->{p}: {n}\n")

        print(f"Wrote: {args.out_confusion_csv}")
        print(f"Wrote: {args.out_confusion_txt}")
        if args.show_confusion:
            print("\nConfusion matrix (preview, rows=target, cols=pred):")
            print(cm_df.iloc[: min(10, len(cm_df)), : min(10, len(cm_df.columns))].to_string())


if __name__ == "__main__":
    main()
