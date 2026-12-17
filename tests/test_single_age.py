"""Exercise the data handoff, tamper checks and portable run relocation."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import single_age as s


class SingleAgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.runtime = self.root / 'runtime'
        self.control = self.runtime / 'control'
        self.control.mkdir(parents=True)
        self.result = self.runtime / f'results/{s.MODEL}'
        (self.result / 'training').mkdir(parents=True)
        (self.control / 'engine.py').write_text('# frozen scientific engine\n')
        s.write(self.control / 'manifest.json', {'files': {'engine.py': s.sha(self.control / 'engine.py')}})
        inp = self.root / 'labels.tif'
        inp.write_bytes(b'original label raster bytes')
        warm = self.root / 'predecessor.pt'
        warm.write_bytes(b'own-chain 4500 weights')
        final = self.result / 'training/unet_LCov5000_chain_final.pt'
        final.write_bytes(b'final 5000 weights')

        def rec(path):
            return dict(path=str(path), bytes=path.stat().st_size, sha256=s.sha(path))

        self.plan = dict(age_bp=5000, previous_age_bp=4500, models=[dict(id=s.MODEL)],
                         chain_binding=dict(model=s.MODEL, age_bp=5000),
                         template_only=False, synthetic=False, warm_checkpoint=rec(warm),
                         inputs={'labels': str(inp)}, input_receipts={'labels': rec(inp)},
                         bundle_manifest_sha256=s.sha(self.control / 'manifest.json'))
        s.write(self.control / 'plan.json', self.plan)
        s.write(self.control / 'plan.sha256.json', dict(sha256=s.sha(self.control / 'plan.json')))
        s.write(self.result / 'completed.json', dict(id=s.MODEL, checkpoint=str(final), checkpoint_sha256=s.sha(final)))
        s.write(self.runtime / 'chain-completed.json', dict(plan_sha256=s.sha(self.control / 'plan.json'), result=rec(self.result / 'completed.json')))
        s.write(self.result / 'checkpoint-provenance.json', dict(note='fixture'))
        self.package = self.root / 'package'

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_relocation_and_duplicate_guard(self):
        s.export(self.runtime, self.package)
        moved = self.root / 'moved'
        self.package.rename(moved)
        meta, original = s.verify(moved)
        output = self.root / 'new-run'
        plan = s.relocate(moved, output, meta, original)
        self.assertEqual(Path(plan['inputs']['labels']).read_bytes(), b'original label raster bytes')
        self.assertEqual(plan['warm_checkpoint']['sha256'], self.plan['warm_checkpoint']['sha256'])
        self.assertEqual(s.sha(output / 'control/plan.json'), s.read(output / 'control/plan.sha256.json')['sha256'])
        self.assertEqual(original, self.plan)
        with self.assertRaises(FileExistsError):
            s.relocate(moved, output, meta, original)

    def test_tampering_is_rejected(self):
        s.export(self.runtime, self.package)
        meta = s.read(self.package / 'package.json')
        (self.package / meta['inputs']['labels']).write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            s.verify(self.package)

    def test_wrong_experiment_or_cold_start_rejected(self):
        for change in ({'age_bp': 10000}, {'models': [{'id': 'B_legacy_onehot'}]},
                       {'warm_checkpoint': None}, {'template_only': True}, {'synthetic': True}):
            plan = copy.deepcopy(self.plan)
            plan.update(change)
            with self.assertRaises(ValueError):
                s.validate_plan(plan)

    def test_path_escape_rejected(self):
        for relative in ('../outside', str(self.root / 'absolute')):
            with self.assertRaises(ValueError):
                s.inside(self.package, relative)

    def test_stale_source_receipt_rejected(self):
        Path(self.plan['inputs']['labels']).write_bytes(b'changed source')
        with self.assertRaises(ValueError):
            s.export(self.runtime, self.package)


if __name__ == '__main__':
    unittest.main()
