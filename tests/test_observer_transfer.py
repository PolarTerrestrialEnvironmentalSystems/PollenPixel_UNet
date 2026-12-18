"""Test the source-to-staging transfer without accessing a shared folder."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import fetch_observer_labels as fetch


class ObserverTransferTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / 'source'
        self.frozen = self.root / 'repo/examples/snapshot_5ka/data/observer_labels/LCov_5000'
        self.frozen.mkdir(parents=True)
        (self.source / 'LCov_5000').mkdir(parents=True)
        self.csv = b'band_index,class_code\n1,50.0\n2,220.0\n3,mask\n'
        self.raster = b'original-raster-fixture'
        for folder in (self.frozen, self.source / 'LCov_5000'):
            (folder / 'band_classes_new.csv').write_bytes(self.csv)
            (folder / 'vote_counts_new.tif').write_bytes(self.raster)
        (self.source / 'not-requested.txt').write_text('must stay on source')
        self.destination = self.root / 'staging/observer_labels'

    def tearDown(self):
        self.temporary.cleanup()

    def run_fetch(self):
        with patch.object(fetch, 'ROOT', self.root / 'repo'), patch.object(fetch, 'AGES', [5000]), \
             contextlib.redirect_stdout(io.StringIO()):
            fetch.fetch(self.source, self.destination)

    def test_byte_copy_receipts_and_no_unrequested_files(self):
        self.run_fetch()
        self.assertEqual((self.destination / 'LCov_5000/vote_counts_new.tif').read_bytes(), self.raster)
        report = json.loads((self.destination.parent / 'observer_labels-transfer.json').read_text())
        self.assertTrue(report['complete'])
        self.assertEqual(report['file_count'], 2)
        self.assertFalse((self.destination / 'not-requested.txt').exists())
        self.assertEqual((self.source / 'LCov_5000/vote_counts_new.tif').read_bytes(), self.raster)

    def test_wrong_schema_rejected_before_copy(self):
        (self.source / 'LCov_5000/band_classes_new.csv').write_bytes(self.csv.replace(b'50.0', b'65.0'))
        with self.assertRaises(ValueError):
            self.run_fetch()
        self.assertFalse(self.destination.exists())

    def test_existing_different_data_never_overwritten(self):
        path = self.destination / 'LCov_5000/vote_counts_new.tif'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'existing different content')
        with self.assertRaises(ValueError):
            self.run_fetch()
        self.assertEqual(path.read_bytes(), b'existing different content')


if __name__ == '__main__':
    unittest.main()
