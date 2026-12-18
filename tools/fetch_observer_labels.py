"""Copy only the 39 corrected observer-label raster/CSV pairs, with byte receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

from data_packages import ROOT, sha

AGES = list(range(1000, 20001, 500))


def schema(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row['band_index']))
    if [int(row['band_index']) for row in rows] != list(range(1, len(rows)+1)) or rows[-1]['class_code'] != 'mask':
        raise ValueError(f'Unexpected band/mask schema: {path}')
    codes = [str(int(float(row['class_code']))) for row in rows[:-1]]
    if len(codes) != len(set(codes)):
        raise ValueError(f'Duplicate class codes: {path}')
    return codes


def fetch(source_root, destination):
    source_root = source_root.resolve(strict=True)
    destination = destination.resolve()
    if destination == source_root or destination.is_relative_to(source_root) or source_root.is_relative_to(destination):
        raise ValueError('Transfer destination must be separate from source')
    # Inventory all requested files before copying anything. No directory-wide copy.
    pairs = [(age, name, source_root / f'LCov_{age}' / name)
             for age in AGES for name in ('vote_counts_new.tif', 'band_classes_new.csv')]
    absent = [str(path) for _, _, path in pairs if not path.is_file()]
    if absent:
        raise FileNotFoundError('Missing source files:\n' + '\n'.join(absent))
    expected_codes = set(schema(ROOT / 'examples/snapshot_5ka/data/observer_labels/LCov_5000/band_classes_new.csv'))
    for age in AGES:
        if set(schema(source_root / f'LCov_{age}/band_classes_new.csv')) != expected_codes:
            raise ValueError(f'Class set differs at {age} BP; no transfer performed')
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for index, (age, name, source) in enumerate(pairs, 1):
        target = destination / f'LCov_{age}' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        before = source.stat()
        print(f'[{index}/{len(pairs)}] {age} BP {name}: {before.st_size:,} bytes', flush=True)
        digest = hashlib.sha256()
        count = 0
        partial = target.with_name(target.name + '.partial')
        if not target.exists():
            with source.open('rb') as inp, partial.open('xb') as out:
                for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                    digest.update(block)
                    count += len(block)
                    out.write(block)
        else:
            with source.open('rb') as inp:
                for block in iter(lambda: inp.read(8 * 1024 * 1024), b''):
                    digest.update(block)
                    count += len(block)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or count != before.st_size:
            raise ValueError(f'Source changed during transfer: {source}')
        actual = target if target.exists() else partial
        if actual.stat().st_size != count or sha(actual) != digest.hexdigest():
            raise ValueError(f'Local copy differs; existing files are never overwritten: {target}')
        if not target.exists():
            partial.rename(target)
        relative = f'LCov_{age}/{name}'
        if age == 5000:
            original = ROOT / 'examples/snapshot_5ka/data/observer_labels' / relative
            if sha(original) != digest.hexdigest():
                raise ValueError('Shared-folder 5 ka source differs from the frozen snapshot input')
        files.append(dict(path=relative, age_bp=age, bytes=count, sha256=digest.hexdigest()))
    report = dict(schema_version=1, complete=True, source_root=str(source_root),
                  copied_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  ages_bp=AGES, files=files, file_count=len(files),
                  total_bytes=sum(item['bytes'] for item in files),
                  class_set=sorted(expected_codes, key=int),
                  policy='Source read-only; exact raster/CSV bytes; SHA-256 verified locally; no resampling or label edits')
    receipt = destination.parent / 'observer_labels-transfer.json'
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(receipt=str(receipt), files=len(files), bytes=report['total_bytes'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--destination', type=Path, default=ROOT / 'data/sequential-source/observer_labels')
    args = parser.parse_args()
    fetch(args.source_root, args.destination)


if __name__ == '__main__':
    main()
