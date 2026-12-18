"""Check D-only scheduling against the actual archived submission controller."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import single_age


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DSubmissionTests(unittest.TestCase):
    def test_preview_submission_and_duplicate_guard(self):
        wrapper = load('d_wrapper', ROOT / 'workflows/sequential_reconstruction/submit_d.py')
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary)
            (suite / 'control').mkdir()
            manifest = ROOT / 'workflows/sequential_reconstruction/engine/manifest.json'
            (suite / 'control/manifest.json').write_bytes(manifest.read_bytes())
            chain = dict(models=['B_legacy_onehot', 'D_swept_onehot'],
                         ages=list(range(1000, 20001, 500)), synthetic=False,
                         resources=dict(jobs=78, maximum_concurrent_gpus=2, max_gpu_hours=936))
            before = copy.deepcopy(chain)
            single_age.write(suite / 'control/chain.json', chain)
            core = ModuleType('core')
            core.read, core.save, core.sha = single_age.read, single_age.write, single_age.sha
            sequential = ModuleType('sequential')
            sequential.verify = lambda *a, **k: (suite, chain)
            calls = []

            def scheduler(command, **options):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, stdout=str(1000+len(calls)), stderr='')

            with patch.dict(sys.modules, {'core': core, 'sequential': sequential}):
                controller = load('submit', ROOT / 'workflows/sequential_reconstruction/engine/submit.py')
                with patch.dict(sys.modules, {'submit': controller}), patch.object(subprocess, 'run', scheduler):
                    with patch.object(sys, 'argv', ['submit_d.py', '--suite', str(suite)]), contextlib.redirect_stdout(io.StringIO()) as output:
                        wrapper.main()
                    preview = json.loads(output.getvalue())
                    self.assertEqual(preview['mode'], 'PREVIEW ONLY')
                    self.assertEqual(len(preview['commands']), 39)
                    self.assertEqual(calls, [])
                    with patch.object(sys, 'argv', ['submit_d.py', '--suite', str(suite), '--submit']), contextlib.redirect_stdout(io.StringIO()):
                        wrapper.main()
                    self.assertEqual(len(calls), 39)
                    self.assertTrue(all(command[-2] == 'D_swept_onehot' for command in calls))
                    self.assertFalse(any(arg.startswith('--dependency=') for arg in calls[0]))
                    for index, command in enumerate(calls[1:], 1):
                        self.assertIn(f'--dependency=afterok:{1000+index}', command)
                    self.assertEqual(chain, before)
                    self.assertEqual(single_age.read(suite / 'control/chain.json'), before)
                    with patch.object(sys, 'argv', ['submit_d.py', '--suite', str(suite), '--submit']), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises(FileExistsError):
                            wrapper.main()
                    self.assertEqual(len(calls), 39)

    def test_incomplete_or_wrong_model_chain_rejected(self):
        wrapper = load('d_wrapper', ROOT / 'workflows/sequential_reconstruction/submit_d.py')
        for chain in [dict(models=['B_legacy_onehot'], ages=list(range(1000, 20001, 500))),
                      dict(models=['D_swept_onehot'], ages=[5000])]:
            with self.assertRaises(ValueError):
                wrapper.d_only(chain)


if __name__ == '__main__':
    unittest.main()
