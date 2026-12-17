"""Export human-readable per-age counts from an already completed batch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    root=parser.parse_args().root.resolve(strict=True)
    plan_path=root/'water_plan.json';plan=json.loads(plan_path.read_text())
    complete=json.loads((root/'water_completed.json').read_text())
    if hashlib.sha256(plan_path.read_bytes()).hexdigest()!=complete['plan_sha256']:
        raise ValueError('Completion belongs to a different plan')
    rows=[]
    for item in complete['files']:
        row=dict(setup=item['setup'],age_bp=item['age_bp'],file=item['file'])
        row.update(item['audit'])
        row['label_ice_pixels']=plan['label_sources'][str(item['age_bp'])]['audit']['counts']['label_ice_pixels']
        row['sha256']=item['product']['sha256'];rows.append(row)
    with (root/'ice_water_counts.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(completed_maps=len(rows),ages=[r['age_bp'] for r in rows],
        added_ice_range=[min(r['label_ice_added_pixels'] for r in rows),max(r['label_ice_added_pixels'] for r in rows)],
        freshwater_range=[min(r['freshwater_pixels_written_210'] for r in rows),max(r['freshwater_pixels_written_210'] for r in rows)],
        output=str(root/'D'),audit_csv=str(root/'ice_water_counts.csv')),indent=2))


if __name__=='__main__':main()
