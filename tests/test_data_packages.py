"""Exercise archive installation and download verification without network access."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import subprocess
import shutil
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import build_data_packages as builder
import data_packages as packages


class DataPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / 'raster.tif'
        self.source.write_bytes(b'original raster bytes\x00\x01')
        self.archives = self.root / 'archives'
        self.manifests = self.root / 'data-packages'
        self.archives.mkdir()
        self.manifests.mkdir()
        file = dict(path='paleo/modern/environment.tif', source=str(self.source),
                    bytes=self.source.stat().st_size, sha256=packages.sha(self.source),
                    required_by=['snapshot', 'production', 'validation'])
        with contextlib.redirect_stdout(io.StringIO()):
            shared, _ = builder.archive('shared-inputs', 'test', [file], [], self.archives, self.manifests, {})
            sequential, _ = builder.archive('sequential-inputs', 'test', [],
                [dict(path='folds/fold_00.json', required_by=['validation'], reason='missing fixture fold')],
                self.archives, self.manifests, {})
        self.catalog = self.manifests / 'catalog.json'
        self.catalog.write_bytes(builder.encoded(dict(schema_version=1, packages={
            'shared-inputs': shared, 'sequential-inputs': sequential})))
        self.archive = self.archives / shared['archive']['filename']
        self.destination = self.root / 'installed/shared-inputs'

    def tearDown(self):
        self.temporary.cleanup()

    def install(self, name='shared-inputs', directory=None):
        entry = packages.read(self.catalog)['packages'][name]
        with contextlib.redirect_stdout(io.StringIO()):
            return packages.install(name, self.archives / entry['archive']['filename'],
                                    directory or self.destination, self.catalog)

    def test_roundtrip_relocation_tampering_and_duplicate_guard(self):
        self.assertTrue(self.install()['complete'])
        moved = self.root / 'moved'
        self.destination.rename(moved)
        self.assertEqual(packages.verify('shared-inputs', moved, self.catalog)['verified_files'], 1)
        with self.assertRaises(FileExistsError):
            self.install(directory=moved)
        (moved / 'paleo/modern/environment.tif').write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            packages.verify('shared-inputs', moved, self.catalog)

    def test_corrupt_archive_rejected_before_extraction(self):
        with self.archive.open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.destination.exists())

    def test_partial_package_verifies_but_blocks_validation(self):
        self.install()
        self.install('sequential-inputs', self.root / 'installed/sequential-inputs')
        report = packages.check_workflow('validation', self.root / 'installed', self.catalog)
        self.assertFalse(report['ready'])
        self.assertEqual(report['missing'][0]['path'], 'folds/fold_00.json')
        with self.assertRaises(ValueError):
            packages.verify('sequential-inputs', self.root / 'installed/sequential-inputs', self.catalog, require_complete=True)

    def test_incomplete_package_cli_returns_failure_status(self):
        destination = self.root / 'installed/sequential-inputs'
        self.install('sequential-inputs', destination)
        result = subprocess.run([sys.executable, str(Path(packages.__file__)), '--catalog', str(self.catalog),
                                 'verify', '--package', 'sequential-inputs', '--directory', str(destination),
                                 '--require-complete'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('incomplete', result.stderr)

    def test_check_selects_the_catalogued_versioned_installation(self):
        self.install()
        versioned = self.root / 'installed/shared-inputs-test'
        self.destination.rename(versioned)
        report = packages.check_workflow('snapshot', self.root / 'installed', self.catalog)
        self.assertTrue(report['ready'])
        self.assertEqual(report['packages'][0]['directory'], str(versioned.resolve()))

    def test_install_cli_uses_current_catalog_archive_by_default(self):
        entry = packages.read(self.catalog)['packages']['shared-inputs']
        folder = self.root / 'dist/data-packages'
        folder.mkdir(parents=True)
        shutil.copyfile(self.archive, folder / entry['archive']['filename'])
        argv = ['data_packages.py','--catalog',str(self.catalog),'install','--package','shared-inputs']
        with patch.object(packages,'ROOT',self.root), patch.object(sys,'argv',argv), contextlib.redirect_stdout(io.StringIO()):
            packages.main()
        self.assertTrue((self.root/'data/packages/shared-inputs/manifest.json').exists())

    def test_download_stream_installs_only_matching_bytes(self):
        with patch.object(packages.urllib.request, 'urlopen', return_value=io.BytesIO(self.archive.read_bytes())) as request:
            with contextlib.redirect_stdout(io.StringIO()):
                result = packages.download('shared-inputs', self.destination, self.root / 'cache',
                                           self.catalog, 'https://archive.example/shared.zip')
        self.assertTrue(result['complete'])
        request.assert_called_once()
        packages.verify('shared-inputs', self.destination, self.catalog)

    def test_absent_url_and_wrong_download_rejected(self):
        with patch.object(packages.urllib.request, 'urlopen') as request:
            with self.assertRaises(ValueError):
                packages.download('shared-inputs', self.destination, self.root / 'cache', self.catalog)
            request.assert_not_called()
        with patch.object(packages.urllib.request, 'urlopen', return_value=io.BytesIO(b'wrong bytes')):
            with self.assertRaises(ValueError):
                packages.download('shared-inputs', self.destination, self.root / 'cache',
                                  self.catalog, 'https://archive.example/shared.zip')
        self.assertFalse(self.destination.exists())

    def test_untrusted_paths_rejected(self):
        for value in ('../escape', '/absolute', 'C:/drive', 'folder\\file', 'a//b', './file'):
            with self.assertRaises(ValueError, msg=value):
                packages.safe_path(self.root, value)

    def test_symlink_member_rejected_even_with_matching_archive_checksum(self):
        entry = packages.read(self.catalog)
        metadata = entry['packages']['shared-inputs']
        with zipfile.ZipFile(self.archive) as source:
            contents = {item.filename: source.read(item) for item in source.infolist()}
        with zipfile.ZipFile(self.archive, 'w') as destination:
            for name, value in contents.items():
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (0o120777 << 16)
                destination.writestr(info, value)
        metadata['archive'].update(bytes=self.archive.stat().st_size, sha256=packages.sha(self.archive))
        self.catalog.write_bytes(builder.encoded(entry))
        with self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.destination.exists())

    def test_sequential_rebuild_reuses_shared_package_unchanged(self):
        before = packages.read(self.catalog)['packages']['shared-inputs']
        shared_manifest_before = (self.manifests / before['manifest']).read_bytes()
        files = [dict(path='observer_labels/LCov_5000/vote_counts_new.tif', source=str(self.source),
                      bytes=self.source.stat().st_size, sha256=packages.sha(self.source),
                      required_by=['production', 'validation'])]
        missing = [dict(path='folds/fold_00.json', required_by=['validation'], reason='missing fixture fold')]
        argv = ['build_data_packages.py', '--shared-inputs', str(self.root),
                '--output', str(self.archives), '--version', 'test2', '--sequential-only']
        with patch.object(builder, 'ROOT', self.root), patch.object(builder, 'collect', return_value=([], [], files, missing)), \
             patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
            builder.main()
        after = packages.read(self.catalog)
        self.assertEqual(after['packages']['shared-inputs'], before)
        self.assertEqual((self.manifests / before['manifest']).read_bytes(), shared_manifest_before)
        self.assertTrue((self.archives / 'sequential-inputs-test2.zip').exists())
        self.assertFalse((self.archives / 'shared-inputs-test2.zip').exists())


if __name__ == '__main__':
    unittest.main()
