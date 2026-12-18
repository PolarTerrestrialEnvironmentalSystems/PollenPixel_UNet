"""Preserve small source/code snapshots so later downloads cannot erase lineage."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    root=parser.parse_args().root.resolve(strict=True)
    plan=json.loads((root/'water_plan.json').read_text())
    completed=json.loads((root/'water_completed.json').read_text())
    sources=[(Path(plan['input_manifest']['path']),'download_manifest.json',plan['input_manifest']['sha256']),
        (HERE/'water_postprocess.py','water_postprocess.py',plan['script_sha256']),
        (HERE/'label_ice_policy.py','label_ice_policy.py',plan['label_policy_sha256']),
        (HERE/'apply_striped.py','apply_striped.py',completed['execution']['adapter_sha256'])]
    destination=root/'provenance';destination.mkdir(exist_ok=False);records=[]
    for source,name,digest in sources:
        data=source.read_bytes()
        if sha(data)!=digest:raise ValueError('Snapshot source no longer matches sealed plan: '+str(source))
        with (destination/name).open('xb') as stream:stream.write(data)
        records.append(dict(file=name,bytes=len(data),sha256=digest,source=str(source)))
    (destination/'manifest.json').write_text(json.dumps(dict(files=records,raw_labels_copied=False),indent=2)+'\n')
    print('Archived frozen download metadata and classification/execution code: '+str(destination))


if __name__=='__main__':main()
