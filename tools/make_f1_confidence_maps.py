#!/usr/bin/env python3
"""Create F1-blended confidence maps for each timeslice.

For every timeslice that has both predicted.tif and confidence.tif in
the output directory:

  new_conf[pixel] = (orig_conf[pixel] + F1[predicted_class]) / 2

where F1 is taken from a per-class per-year CSV (confidence_analysis_added_metrics.csv).
If a class has no F1 value (NA / missing), the original confidence is kept unchanged.

Output: landcover_LCov{year}_confidence_f1blend.tif  (float32 GeoTIFF, nodata=-1)

Usage:
    python tools/make_f1_confidence_maps.py \\
        --output-dir /path/to/outputs_timeslices_2505 \\
        --metrics-csv /path/to/confidence_analysis_added_metrics.csv

    # Process only specific years:
    python tools/make_f1_confidence_maps.py \\
        --output-dir /path/to/outputs_timeslices_2505 \\
        --metrics-csv /path/to/confidence_analysis_added_metrics.csv \\
        --years 1000 5000 10000
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio as rio

YEAR_RE = re.compile(r"landcover_LCov(-?\d+)_predicted\.tif$")


def load_f1_lookup(csv_path: Path) -> dict[int, dict[int, float]]:
    """Return {year: {class_code: f1}} from the metrics CSV."""
    df = pd.read_csv(csv_path)
    # Normalise column name (strip quotes if present)
    df.columns = [c.strip('"') for c in df.columns]

    required = {"year", "class_code", "F1"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"ERROR: CSV is missing columns: {missing}\n  Found: {list(df.columns)}")

    lookup: dict[int, dict[int, float]] = {}
    for _, row in df.iterrows():
        year = int(row["year"])
        code = int(row["class_code"])
        f1_raw = row["F1"]
        try:
            f1 = float(f1_raw)
            if not np.isfinite(f1):
                f1 = float("nan")
        except (ValueError, TypeError):
            f1 = float("nan")  # "NA" or missing
        lookup.setdefault(year, {})[code] = f1
    return lookup


def list_pairs(output_dir: Path) -> list[tuple[int, Path, Path]]:
    """Find years with both predicted.tif and confidence.tif."""
    pairs = []
    for pred_tif in sorted(output_dir.glob("landcover_LCov*_predicted.tif")):
        m = YEAR_RE.search(pred_tif.name)
        if not m:
            continue
        year = int(m.group(1))
        conf_tif = output_dir / f"landcover_LCov{year}_confidence.tif"
        if conf_tif.exists():
            pairs.append((year, pred_tif, conf_tif))
    pairs.sort(key=lambda t: t[0])
    return pairs


def process_one(
    year: int,
    pred_tif: Path,
    conf_tif: Path,
    f1_for_year: dict[int, float],
    output_dir: Path,
    skip_existing: bool,
) -> None:
    out_tif = output_dir / f"landcover_LCov{year}_confidence_f1blend.tif"
    if skip_existing and out_tif.exists():
        print(f"  {year:>6} BP — skip (exists)")
        return

    with rio.open(pred_tif) as P:
        pred = P.read(1).astype(np.int32)
        pred_nd = int(P.nodata) if P.nodata is not None else 255
        profile = P.profile.copy()

    with rio.open(conf_tif) as C:
        conf = C.read(1).astype(np.float32)
        conf_nd = float(C.nodata) if C.nodata is not None else -1.0

    # Build F1 lookup array: max possible class code
    all_codes = np.unique(pred)
    valid_codes = all_codes[all_codes != pred_nd]
    max_code = int(valid_codes.max()) if valid_codes.size > 0 else 0
    f1_arr = np.full(max_code + 1, float("nan"), dtype=np.float32)
    for code in valid_codes:
        f1_val = f1_for_year.get(int(code), float("nan"))
        if 0 <= code <= max_code:
            f1_arr[code] = f1_val

    # Map predicted class → F1 per pixel
    clipped = np.clip(pred, 0, max_code)
    f1_map = f1_arr[clipped]  # [H,W] float32, nan where no F1

    # Pixels that are sea/nodata or have invalid confidence
    nodata_mask = (pred == pred_nd) | (conf == conf_nd)

    # Blend: where F1 is available use mean; otherwise keep original confidence
    has_f1 = np.isfinite(f1_map) & ~nodata_mask
    blended = conf.copy()
    blended[has_f1] = (conf[has_f1] + f1_map[has_f1]) / 2.0
    blended[nodata_mask] = conf_nd  # keep nodata

    n_blended = int(has_f1.sum())
    n_fallback = int((~has_f1 & ~nodata_mask).sum())
    n_nodata = int(nodata_mask.sum())

    # Write output
    out_profile = profile.copy()
    out_profile.update(dtype="float32", nodata=conf_nd, compress="lzw")
    with rio.open(out_tif, "w", **out_profile) as dst:
        dst.write(blended, 1)
        dst.update_tags(
            description="Blended confidence: mean(UNet softmax conf, class F1)",
            source_predicted=pred_tif.name,
            source_confidence=conf_tif.name,
        )

    print(
        f"  {year:>6} BP — blended={n_blended:>10,}px  "
        f"fallback(no-F1)={n_fallback:>8,}px  "
        f"nodata={n_nodata:>10,}px  → {out_tif.name}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Create F1-blended confidence maps for timeslice outputs"
    )
    ap.add_argument(
        "--output-dir", required=True, type=Path,
        help="Directory containing landcover_LCov*_predicted.tif and _confidence.tif",
    )
    ap.add_argument(
        "--metrics-csv", required=True, type=Path,
        help="CSV with columns: year, class_code, F1  (confidence_analysis_added_metrics.csv)",
    )
    ap.add_argument(
        "--years", nargs="*", type=int, default=None,
        help="Process only these years (default: all available)",
    )
    ap.add_argument(
        "--no-skip", action="store_true",
        help="Overwrite existing output files (default: skip if exists)",
    )
    args = ap.parse_args()

    if not args.output_dir.exists():
        sys.exit(f"ERROR: output-dir not found: {args.output_dir}")
    if not args.metrics_csv.exists():
        sys.exit(f"ERROR: metrics-csv not found: {args.metrics_csv}")

    print(f"Loading F1 lookup from {args.metrics_csv.name} …")
    f1_lookup = load_f1_lookup(args.metrics_csv)
    print(f"  → {len(f1_lookup)} years, "
          f"{sum(len(v) for v in f1_lookup.values())} class entries")

    pairs = list_pairs(args.output_dir)
    if not pairs:
        sys.exit(f"ERROR: No predicted+confidence pairs found in {args.output_dir}")

    if args.years:
        year_set = set(args.years)
        pairs = [(y, p, c) for y, p, c in pairs if y in year_set]
        if not pairs:
            sys.exit(f"ERROR: None of the requested years found in output-dir")

    print(f"\nProcessing {len(pairs)} timeslice(s) …")
    print(f"{'─'*80}")

    for year, pred_tif, conf_tif in pairs:
        f1_for_year = f1_lookup.get(year, {})
        if not f1_for_year:
            print(f"  {year:>6} BP — WARNING: no F1 data in CSV, using original confidence only")
        process_one(
            year=year,
            pred_tif=pred_tif,
            conf_tif=conf_tif,
            f1_for_year=f1_for_year,
            output_dir=args.output_dir,
            skip_existing=not args.no_skip,
        )

    print(f"{'─'*80}")
    print(f"Done. Output files: landcover_LCov{{year}}_confidence_f1blend.tif")


if __name__ == "__main__":
    main()
