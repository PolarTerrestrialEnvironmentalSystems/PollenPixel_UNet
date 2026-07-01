#!/usr/bin/env python3
"""
Quick analysis of predicted landcover timeslices (>= min year).

Focus: speed + robustness
- Robust filename parsing (regex)
- Percent changed vs previous slice
- Optional similarity to modern LC
- Optional class distribution percentages
- Writes CSV + flagged years text file
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio as rio


YEAR_RE = re.compile(r"landcover_LCov(-?\d+)_predicted\.tif$")


def parse_year(path: Path) -> int | None:
    m = YEAR_RE.search(path.name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def iter_predicted_tifs(outputs_dir: Path) -> list[tuple[int, Path]]:
    files = sorted(outputs_dir.glob("landcover_LCov*_predicted.tif"))
    out: list[tuple[int, Path]] = []
    skipped = 0
    for p in files:
        y = parse_year(p)
        if y is None:
            skipped += 1
            continue
        out.append((y, p))
    out.sort(key=lambda t: t[0])
    if skipped:
        print(f"[info] skipped {skipped} files with unexpected names")
    return out


def class_distribution(arr: np.ndarray, nodata: float | int | None) -> dict[int, float]:
    if nodata is None:
        mask = np.ones(arr.shape, dtype=bool)
    else:
        mask = arr != nodata
    vals, counts = np.unique(arr[mask], return_counts=True)
    total = counts.sum()
    if total == 0:
        return {}
    return {int(v): float(100.0 * c / total) for v, c in zip(vals, counts)}


def pct_changed(prev: np.ndarray, cur: np.ndarray, nodata: float | int | None) -> float:
    if nodata is None:
        mask = np.ones(cur.shape, dtype=bool)
    else:
        mask = cur != nodata
    denom = int(mask.sum())
    if denom == 0:
        return 0.0
    same = ((prev == cur) & mask).sum()
    return float(100.0 * (1.0 - same / denom))


def similarity_to_modern(
    cur: np.ndarray,
    cur_nodata: float | int | None,
    modern: np.ndarray,
    modern_nodata: float | int | None,
) -> float:
    if cur_nodata is None:
        cur_mask = np.ones(cur.shape, dtype=bool)
    else:
        cur_mask = cur != cur_nodata

    if modern_nodata is None:
        modern_mask = np.ones(modern.shape, dtype=bool)
    else:
        modern_mask = modern != modern_nodata

    mask = cur_mask & modern_mask
    denom = int(mask.sum())
    if denom == 0:
        return float("nan")
    same = ((cur == modern) & mask).sum()
    return float(100.0 * same / denom)


def analyze(
    outputs_dir: Path,
    modern_tif: Path,
    min_year: int,
    change_flag_pct: float,
    include_modern_similarity: bool,
    include_class_distribution: bool,
    max_slices: int | None,
) -> tuple[pd.DataFrame, list[int]]:
    items = [(y, p) for y, p in iter_predicted_tifs(outputs_dir) if y >= min_year]
    if max_slices is not None:
        items = items[:max_slices]

    if not items:
        raise RuntimeError(f"No predicted TIFFs found in {outputs_dir} for year >= {min_year}")

    modern = None
    modern_nodata = None
    if include_modern_similarity:
        with rio.open(modern_tif) as src:
            modern = src.read(1)
            modern_nodata = src.nodata

    rows: list[dict] = []
    prev_arr = None
    prev_year = None

    for i, (year, tif) in enumerate(items, start=1):
        with rio.open(tif) as src:
            arr = src.read(1)
            nodata = src.nodata

        row = {
            "year": year,
            "file": tif.name,
            "changed_vs_prev_pct": np.nan,
            "prev_year": prev_year,
            "sim_modern_pct": np.nan,
            "n_classes": np.nan,
            "top_class": "",
            "top_class_pct": np.nan,
        }

        if prev_arr is not None:
            row["changed_vs_prev_pct"] = pct_changed(prev_arr, arr, nodata)

        if include_modern_similarity and modern is not None:
            row["sim_modern_pct"] = similarity_to_modern(arr, nodata, modern, modern_nodata)

        dist = class_distribution(arr, nodata) if include_class_distribution else {}
        if dist:
            row["n_classes"] = len(dist)
            top_class, top_pct = max(dist.items(), key=lambda kv: kv[1])
            row["top_class"] = top_class
            row["top_class_pct"] = top_pct
            row["class_dist_pct"] = dist

        rows.append(row)
        prev_arr = arr
        prev_year = year
        if i % 10 == 0 or i == len(items):
            print(f"processed {i}/{len(items)}: LCov_{year}")

    df = pd.DataFrame(rows)
    flagged = (
        df.loc[df["changed_vs_prev_pct"].fillna(0) >= change_flag_pct, "year"]
        .astype(int)
        .tolist()
    )
    return df, flagged


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick timeslice analysis >=10000 BP")
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs"),
        help="Directory containing landcover_LCov*_predicted.tif",
    )
    parser.add_argument(
        "--modern-tif",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/paleo/modern/ALA_reclass.tif"),
        help="Modern LC tif used for optional similarity metric",
    )
    parser.add_argument("--min-year", type=int, default=10000)
    parser.add_argument(
        "--change-flag-pct",
        type=float,
        default=5.0,
        help="Flag slices where changed_vs_prev_pct >= threshold",
    )
    parser.add_argument(
        "--no-modern-similarity",
        action="store_true",
        help="Disable similarity-to-modern metric for extra speed",
    )
    parser.add_argument(
        "--no-class-dist",
        action="store_true",
        help="Disable class distribution extraction for extra speed",
    )
    parser.add_argument(
        "--max-slices",
        type=int,
        default=None,
        help="Optional limit for quick smoke testing",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/ts_stats_post10000.csv"),
    )
    parser.add_argument(
        "--out-flags",
        type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs/ts_flags_post10000.txt"),
    )
    args = parser.parse_args()

    df, flagged = analyze(
        outputs_dir=args.outputs_dir,
        modern_tif=args.modern_tif,
        min_year=args.min_year,
        change_flag_pct=args.change_flag_pct,
        include_modern_similarity=not args.no_modern_similarity,
        include_class_distribution=not args.no_class_dist,
        max_slices=args.max_slices,
    )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    args.out_flags.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_flags, "w", encoding="utf-8") as f:
        f.write("# Flagged years (changed_vs_prev_pct >= threshold)\n")
        f.write(f"threshold_pct={args.change_flag_pct}\n")
        for y in flagged:
            f.write(f"{y}\n")

    print("\n=== quick summary ===")
    print(f"rows: {len(df)}")
    print(f"csv : {args.out_csv}")
    print(f"flag: {args.out_flags}")
    print(f"flagged years: {flagged[:15]}{' ...' if len(flagged) > 15 else ''}")


if __name__ == "__main__":
    main()
