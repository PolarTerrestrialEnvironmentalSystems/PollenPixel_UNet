"""Verify byte-preserved workflow sources and the included 5 ka references."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def excluded(path):
    parts = path.relative_to(ROOT).parts
    return parts[0] in ('data', 'runs', 'dist', '.git') or '__pycache__' in parts


def main():
    provenance = json.loads((ROOT / 'provenance/sources.json').read_text(encoding='utf-8'))
    count = 0
    for relative, receipt in provenance['files'].items():
        path = ROOT / relative
        if path.stat().st_size != receipt['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != receipt['sha256']:
            raise ValueError(f'Changed source or reference: {relative}')
        count += 1
    for path in ROOT.rglob('*.py'):
        if not excluded(path):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    candidates = [p for p in ROOT.rglob('*') if p.is_file() and not excluded(p)]
    too_large = [str(p.relative_to(ROOT)) for p in candidates if p.stat().st_size >= 45 * 1024 * 1024]
    if too_large:
        raise ValueError(f'Files exceed repository policy (45 MiB): {too_large}')
    print(f'Verified {count} source/reference hashes; Python syntax and 45 MiB file limit passed.')


if __name__ == '__main__':
    main()
