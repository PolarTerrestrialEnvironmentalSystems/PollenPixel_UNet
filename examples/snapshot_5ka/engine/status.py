"""Lightweight saved status; python -S works without scientific packages."""
import argparse
import json
from pathlib import Path


def status(suite):
    suite = Path(suite)
    design = json.loads((suite / 'control/snapshots.json').read_text(encoding='utf-8-sig'))
    rows = []
    for task in design['tasks']:
        target = suite / 'fits' / task['series'] / str(task['age_bp'])
        result = target / 'results' / design['model']
        done = result / 'completed.json'
        state = ('complete' if done.exists() else 'failed' if (target / 'failed.json').exists()
                 else 'started' if (result / 'started.json').exists() else 'prepared')
        row = dict(index=task['index'], series=task['series'], age_bp=task['age_bp'], state=state)
        if done.exists():
            receipt = json.loads(done.read_text(encoding='utf-8-sig'))
            row.update(updates=receipt['steps'], maps=len(receipt['maps']))
        rows.append(row)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    print(json.dumps(status(p.parse_args().suite), indent=2))
