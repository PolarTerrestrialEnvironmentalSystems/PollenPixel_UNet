"""Standard-library status; run with python -S, without scientific imports."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',type=Path,required=True)
args=p.parse_args();chain=json.loads((args.suite/'control/chain.json').read_text())
rows=[]
for model in chain['models']:
    for age in chain['ages']:
        root=args.suite/'chains'/model/str(age)
        state='complete' if (root/'chain-completed.json').exists() else 'failed' if (root/'failed.json').exists() else 'started' if root.exists() else 'not started'
        rows.append(dict(model=model,age_bp=age,state=state))
print(json.dumps(rows,indent=2))
