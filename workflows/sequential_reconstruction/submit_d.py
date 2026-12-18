"""Preview or submit only D from the unchanged, prepared B/D production engine."""
import argparse
import copy
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

MODEL = 'D_swept_onehot'


def d_only(chain):
    if MODEL not in chain['models'] or chain['ages'] != list(range(1000, 20001, 500)):
        raise ValueError('Require the complete original production D chain')
    selected = copy.deepcopy(chain)
    selected['models'] = [MODEL]
    selected['resources'].update(jobs=39, maximum_concurrent_gpus=1, max_gpu_hours=39*12)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--submit', action='store_true')
    args = parser.parse_args()
    suite = args.suite.resolve(strict=True)
    expected = Path(__file__).resolve().parent / 'engine/manifest.json'
    actual = suite / 'control/manifest.json'
    if hashlib.sha256(actual.read_bytes()).digest() != hashlib.sha256(expected.read_bytes()).digest():
        raise ValueError('Prepared suite uses a different production engine')
    sys.path.insert(0, str(suite / 'control'))
    import submit as submission
    original_verify = submission.verify

    def verify_d(*positional, **options):
        verified_suite, chain = original_verify(*positional, **options)
        return verified_suite, d_only(chain)

    # Narrow only the scheduler's view. The frozen chain and scientific engine
    # remain unchanged; original worker/receipt verification still checks them.
    with patch.object(submission, 'verify', verify_d):
        submission.submit(suite, execute=args.submit)


if __name__ == '__main__':
    main()
