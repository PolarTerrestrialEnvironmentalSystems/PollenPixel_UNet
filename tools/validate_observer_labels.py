"""Validate transferred observer-label hashes, grids and band schemas."""
import argparse
import json
from pathlib import Path

from data_packages import ROOT, check_file, read
from fetch_observer_labels import AGES, schema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=ROOT / 'data/sequential-source/observer_labels')
    parser.add_argument('--receipt', type=Path, default=ROOT / 'data/sequential-source/observer_labels-transfer.json')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/packages/shared-inputs/paleo/modern/all_ENVI_ALA_masked.tif')
    parser.add_argument('--output', type=Path, default=ROOT / 'data-packages/observer-labels-validation.json')
    args = parser.parse_args()
    import rasterio as rio
    transfer = read(args.receipt)
    if not transfer['complete'] or transfer['ages_bp'] != AGES or transfer['file_count'] != 78:
        raise ValueError('Transfer receipt is incomplete')
    for item in transfer['files']:
        check_file(args.labels / item['path'], item)
    expected = set(transfer['class_set'])
    rows = []
    with rio.open(args.reference) as reference:
        for age in AGES:
            folder = args.labels / f'LCov_{age}'
            codes = schema(folder / 'band_classes_new.csv')
            if set(codes) != expected:
                raise ValueError(f'Class set differs at {age}')
            with rio.open(folder / 'vote_counts_new.tif') as src:
                if (src.width, src.height, src.crs) != (reference.width, reference.height, reference.crs):
                    raise ValueError(f'Raster grid differs at {age}')
                if max(abs(a-b) for a, b in zip(src.transform, reference.transform)) > 1e-9:
                    raise ValueError(f'Raster transform differs at {age}')
                if src.count != len(codes)+1 or set(src.dtypes) != {'uint8'}:
                    raise ValueError(f'Raster band schema differs at {age}')
                rows.append(dict(age_bp=age, width=src.width, height=src.height,
                                 bands=src.count, dtype=src.dtypes[0]))
    report = dict(passed=True, ages_checked=len(rows), file_hashes_verified=len(transfer['files']),
                  grid_matches_shared_predictors=True, class_set=sorted(expected, key=int), rows=rows,
                  note='Metadata and exact-byte validation; no label pixels altered and no model training performed')
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(passed=True, ages_checked=len(rows), file_hashes_verified=78)), flush=True)


if __name__ == '__main__':
    main()
