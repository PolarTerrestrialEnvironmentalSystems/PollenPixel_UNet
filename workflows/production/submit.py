"""Preview 78 dependent jobs by default. Only explicit --submit invokes sbatch."""
import argparse
import json
import subprocess
from pathlib import Path
from core import read,save,sha
from sequential import verify


def command(suite,model,age,dependency=None):
    suite=Path(suite)
    args=['sbatch','--parsable',f'--chdir={suite}',f'--output={suite}/logs/{model}-{age}-%j.out',
          f'--job-name=seq{model[0]}_{age}']
    if dependency:args.append(f'--dependency=afterok:{dependency}')
    return args+[str(suite/'control/worker.sbatch'),str(suite),model,str(age)]


def submit(suite,execute=False,*,test_runner=None):
    suite,chain=verify(suite,require_preflight=True)
    if chain['synthetic'] and test_runner is None:raise ValueError('Cannot submit synthetic suite')
    if test_runner is not None and not chain['synthetic']:raise ValueError('Test runner forbidden for real suite')
    preview=[]
    for model in chain['models']:
        for i,age in enumerate(chain['ages']):
            dependency=f'<{model}_{chain["ages"][i-1]}_JOB_ID>' if i else None
            preview.append(command(suite,model,age,dependency))
    print(json.dumps(dict(mode='SUBMIT' if execute else 'PREVIEW ONLY',resources=chain['resources'],commands=preview),indent=2),flush=True)
    if not execute:return preview
    path=suite/'submission.json';state=dict(state='started',jobs=[],chain_sha256=sha(suite/'control/chain.json'))
    with path.open('x') as stream:json.dump(state,stream,indent=2)
    runner=test_runner or subprocess.run
    for model in chain['models']:
        previous=None
        for age in chain['ages']:
            cmd=command(suite,model,age,previous)
            state['in_flight']=cmd;save(path,state)
            result=runner(cmd,capture_output=True,text=True,check=True)
            job=result.stdout.strip().split(';',1)[0]
            if not job.isdigit():raise ValueError('Unrecognized sbatch reply; inspect submission.json, never resubmit blindly')
            state['jobs'].append(dict(model=model,age_bp=age,job_id=job,command=cmd))
            previous=job;state.pop('in_flight');save(path,state)
    state['state']='submitted';save(path,state)
    return state


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',type=Path,required=True);p.add_argument('--submit',action='store_true')
    args=p.parse_args();submit(args.suite,args.submit)
