"""Preview one independent ten-task Slurm array; --submit explicitly submits it."""
import argparse
import json
import subprocess
from pathlib import Path
from core import save, sha
from snapshots import verify


def command(suite, concurrency=4):
    if not 1 <= concurrency <= 10:
        raise ValueError('Concurrency must be between 1 and 10')
    suite = Path(suite)
    return ['sbatch', '--parsable', f'--array=0-9%{concurrency}',
            f'--chdir={suite}', '--job-name=reviewD',
            f'--output={suite}/logs/snapshot-%A_%a.out',
            str(suite / 'control/worker.sbatch'), str(suite)]


def submit(suite, execute=False, concurrency=4, *, test_runner=None):
    suite, design = verify(suite, require_preflight=True)
    if design['synthetic'] and test_runner is None:
        raise ValueError('Synthetic suite cannot be submitted')
    if test_runner is not None and not design['synthetic']:
        raise ValueError('Fake runner forbidden for scientific suite')
    cmd = command(suite, concurrency)
    print(json.dumps(dict(mode='SUBMIT' if execute else 'PREVIEW ONLY', command=cmd,
        tasks=[{k: t[k] for k in ['index', 'series', 'age_bp']} for t in design['tasks']],
        resources=design['resources'], maximum_concurrent_gpus=concurrency), indent=2), flush=True)
    if not execute:
        return cmd
    # Never submit completed or partially executed suites under a new array ID.
    if any((suite / 'fits').rglob('started.json')):
        raise ValueError('A fit has already started in this suite; do not resubmit')
    path = suite / 'submission.json'
    state = dict(state='started', command=cmd, design_sha256=sha(suite / 'control/snapshots.json'))
    with path.open('x', encoding='utf-8') as stream:
        json.dump(state, stream, indent=2)
    try:
        reply = (test_runner or subprocess.run)(cmd, capture_output=True, text=True, check=True)
        job = reply.stdout.strip().split(';', 1)[0]
        if not job.isdigit():
            raise ValueError('Unrecognized sbatch reply; inspect Slurm before any further action')
        state.update(state='submitted', array_job_id=job, stdout=reply.stdout)
        save(path, state)
        return state
    except BaseException as exc:
        state.update(state='failed_or_uncertain', error=str(exc))
        save(path, state)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--submit', action='store_true')
    p.add_argument('--concurrency', type=int, default=4)
    args = p.parse_args()
    submit(args.suite, args.submit, args.concurrency)
