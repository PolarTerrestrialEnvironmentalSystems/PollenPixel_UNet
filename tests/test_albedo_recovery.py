"""Offline recovery tests. SSH is replaced with a local read-only exporter."""
import argparse
import base64
import contextlib
import copy
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import albedo_input_contract as contract
import albedo_export_inputs as exporter
import build_data_packages as builder
import recover_albedo_inputs as recovery

try:
    from geospatial_runtime import configure_rasterio_data
    configure_rasterio_data()
    import numpy as np
    import rasterio as rio
    from affine import Affine
    HAS_RASTERS = True
except ImportError:
    HAS_RASTERS = False


class AlbedoRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.repo = self.root / 'repo'
        self.remote = self.root / 'remote'
        self.remote.mkdir()
        self.grid = dict(width=2304, height=256, crs='EPSG:4326',
                         transform=[.002777777777778, 0., -172., 0., -.002777777777778, 72., 0., 0., 1.])
        self.shared = self.repo / 'data/packages/shared-inputs'
        self.source = self.repo / 'data/sequential-source'
        self.output = self.repo / 'dist/data-packages'
        for folder in (self.shared, self.source, self.output, self.repo / 'data-packages', self.repo / 'provenance', self.repo / 'tools'):
            folder.mkdir(parents=True, exist_ok=True)
        self.geometry = recovery.load_geometry()
        self.folds = []
        for fold_index in range(3):
            tiles = []
            for col in range(9):
                split = 'train' if col == 0 else 'test' if col == 8 else 'validation' if col == 2+2*fold_index else 'buffer'
                tiles.append(dict(window=[col*256, 0, 256, 256], split=split))
            self.folds.append(dict(**self.grid, tile_size=256, buffer_pixels=256, tiles=tiles))
        original = recovery.expected_contract()
        self.expected = dict(ice_policy=original['ice_policy'], ice_source_name=original['ice_source_name'],
                             grid=self.grid, fold_reference=dict(width=2304, height=256, buffer_pixels=256,
                                 fold_01_geometry_sha256=self.geometry.geometry_id(self.folds[1])))
        for relative in builder.SHARED:
            path = self.shared / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture supporting input')
        water = self.shared / 'paleo/modern/water_mask.tif'
        env = self.shared / 'paleo/modern/all_ENVI_ALA_masked.tif'
        if HAS_RASTERS:
            profile = dict(driver='GTiff', width=2304, height=256, count=1, dtype='uint8',
                           crs='EPSG:4326', transform=Affine(*self.grid['transform'][:6]), compress='deflate', nodata=255)
            for path in (water, env):
                with rio.open(path, 'w', **profile) as dst:
                    dst.write(np.zeros((1,256,2304), dtype='uint8'))
        self.expected['water_sha256'] = contract.sha(water)
        self.ice_root = self.remote / 'cache'
        self.fold_root = self.remote / 'folds'
        self.ice_root.mkdir()
        self.fold_root.mkdir()
        masks = {}
        for age in contract.AGES:
            relative = f'nested/cache_{age}.tif'
            path = self.ice_root / relative
            path.parent.mkdir(exist_ok=True)
            if HAS_RASTERS:
                with rio.open(path, 'w', **profile) as dst:
                    dst.write(np.zeros((1,256,2304), dtype='uint8'))
            else:
                path.write_bytes(b'ice fixture')
            masks[str(age)] = dict(file=relative, source_index=(26100-age)//100, sha256=contract.sha(path))
        base = dict(policy=self.expected['ice_policy'], source_sha256='1'*64, source_name=self.expected['ice_source_name'],
                    grid=self.grid, water_mask_sha256=self.expected['water_sha256'])
        self.ice = dict(**base, source_id=contract.identity(base), masks=masks)
        self.ice['mask_id'] = contract.identity(self.ice)
        self.write(self.ice_root / 'manifest.json', self.ice)
        for i, fold in enumerate(self.folds):
            self.write(self.fold_root / f'fold_{i:02d}.json', fold)
        self.config = dict(project=str(self.remote), ice_manifest=str(self.ice_root / 'manifest.json'),
                           ice_source_plan='unused', fold_dir=str(self.fold_root), expected=self.expected, max_bytes=128*1024*1024)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(builder.encoded(value))

    def transfer(self):
        transfer = self.root / 'transfer'
        transfer.mkdir()
        self.write(transfer / 'request.json', self.config)
        with (transfer / 'inputs.tar').open('wb') as stream, contextlib.redirect_stderr(io.StringIO()):
            exporter.export(self.config, stream, self.geometry)
        return transfer

    def test_export_and_receive_exact_original_bytes_and_nested_names(self):
        before = {p: contract.sha(p) for p in self.remote.rglob('*') if p.is_file()}
        transfer = self.transfer()
        receipt, ice, folds = recovery.receive(transfer, self.expected)
        self.assertEqual(len(receipt['files']), 43)
        self.assertEqual(ice, self.ice)
        self.assertEqual(folds, self.folds)
        self.assertTrue((transfer / 'files/dynamic_ice/nested/cache_1000.tif').exists())
        self.assertEqual(before, {p: contract.sha(p) for p in self.remote.rglob('*') if p.is_file()})

    def test_wrong_ice_chronology_water_and_missing_age_are_rejected(self):
        for change in ('chronology', 'water', 'missing'):
            ice = copy.deepcopy(self.ice)
            if change == 'chronology': ice['masks']['1000']['source_index'] += 1
            if change == 'water': ice['water_mask_sha256'] = '0'*64
            if change == 'missing': del ice['masks']['20000']
            ice['mask_id'] = contract.identity({k:v for k,v in ice.items() if k != 'mask_id'})
            with self.assertRaises(ValueError):
                contract.validate_ice(ice, self.expected)

    def test_wrong_fold_family_and_escaping_cache_path_are_rejected(self):
        folds = copy.deepcopy(self.folds)
        folds[0] = copy.deepcopy(folds[1])
        with self.assertRaises(ValueError):
            contract.validate_folds(folds, self.expected, self.geometry)
        ice = copy.deepcopy(self.ice)
        ice['masks']['1000']['file'] = '../escape.tif'
        ice['mask_id'] = contract.identity({k:v for k,v in ice.items() if k != 'mask_id'})
        with self.assertRaises(ValueError):
            contract.validate_ice(ice, self.expected)

    def test_tampered_transfer_is_rejected(self):
        transfer = self.transfer()
        archive = transfer / 'inputs.tar'
        with tarfile.open(archive, 'r:') as inp:
            members = [(m.name, inp.extractfile(m).read()) for m in inp.getmembers()]
        with tarfile.open(archive, 'w:') as out:
            for name, value in members:
                if name.endswith('cache_1000.tif'):
                    value = b'x'*len(value)
                info = tarfile.TarInfo(name)
                info.size = len(value)
                out.addfile(info, io.BytesIO(value))
        with self.assertRaises(ValueError):
            recovery.receive(transfer, self.expected)

    def test_export_rejects_changed_source_before_any_output(self):
        (self.ice_root / 'nested/cache_1000.tif').write_bytes(b'changed source')
        output = io.BytesIO()
        with self.assertRaises(ValueError):
            exporter.export(self.config, output, self.geometry)
        self.assertEqual(output.getvalue(), b'')

    def test_registered_production_ice_manifest_is_preferred_and_sealed(self):
        chain = self.remote / 'control/chain.json'
        manifest = self.ice_root / 'manifest.json'
        self.write(chain, dict(inventory=dict(ice_manifest=str(manifest),
            ice_manifest_receipt=dict(path=str(manifest),bytes=manifest.stat().st_size,sha256=contract.sha(manifest)))))
        self.write(chain.with_name('chain.sha256.json'), dict(sha256=contract.sha(chain)))
        registered_expected = dict(self.expected,production_chain_sha256=contract.sha(chain))
        config = dict(self.config, expected=registered_expected, ice_manifest=None, production_chain=str(chain), ice_source_plan='does-not-exist')
        receipt = exporter.inventory(config,self.geometry)
        self.assertEqual(len(receipt['files']),43)
        with self.assertRaises(ValueError):
            exporter.inventory(dict(config,expected=dict(registered_expected,production_chain_sha256='0'*64)),self.geometry)
        with manifest.open('ab') as stream: stream.write(b'\n')
        with self.assertRaises(ValueError):
            exporter.inventory(config,self.geometry)
        with self.assertRaises(ValueError):
            exporter.inventory(dict(config,ice_manifest=str(manifest)),self.geometry)

    def test_metadata_only_fold_copies_are_not_ambiguous(self):
        for i, folder in enumerate(['data_tgs/prepared/selection_source/stage_1b_setup','data_tgs/prepared/stage_1a/folds']):
            for n, fold in enumerate(self.folds):
                self.write(self.remote / folder / f'fold_{n:02d}.json', dict(fold,extra_metadata=i))
        with contextlib.redirect_stderr(io.StringIO()):
            receipt = exporter.inventory(dict(self.config,fold_dir=None),self.geometry)
        selection = receipt['fold_selection']
        self.assertEqual(len(selection['candidates']),2)
        self.assertEqual(selection['candidates'][0]['geometry_sha256'],selection['candidates'][1]['geometry_sha256'])
        self.assertNotEqual(selection['candidates'][0]['file_sha256'],selection['candidates'][1]['file_sha256'])
        self.assertEqual(selection['selected_directory'],str(self.remote/'data_tgs/prepared/selection_source/stage_1b_setup'))

    def test_different_fold_geometry_still_reports_candidates_and_stops(self):
        directories = ['data_tgs/prepared/selection_source/stage_1b_setup','data_tgs/prepared/stage_1a/folds']
        for i, folder in enumerate(directories):
            folds = self.folds if i == 0 else [self.folds[2],self.folds[1],self.folds[0]]
            for n, fold in enumerate(folds):
                self.write(self.remote/folder/f'fold_{n:02d}.json',fold)
        with self.assertRaises(ValueError) as error:
            exporter.inventory(dict(self.config,fold_dir=None),self.geometry)
        self.assertIn('--fold-dir',str(error.exception))
        for folder in directories:
            self.assertIn(str(self.remote/folder),str(error.exception))
        self.assertIn(self.geometry.geometry_id(self.folds[0]),str(error.exception))

    def test_symlink_tar_member_rejected_before_extraction(self):
        transfer = self.transfer()
        with tarfile.open(transfer/'inputs.tar','a') as archive:
            item = tarfile.TarInfo('dynamic_ice/link.tif'); item.type=tarfile.SYMTYPE; item.linkname='/outside'
            archive.addfile(item)
        with self.assertRaises(ValueError):
            recovery.receive(transfer,self.expected)
        self.assertFalse((transfer/'files').exists())

    def test_failed_ssh_retains_partial_without_promoting_inputs(self):
        args = argparse.Namespace(host='fixture-host',remote_python='python3',project=str(self.remote),
            ice_manifest=str(self.ice_root/'manifest.json'),ice_source_plan=None,production_chain=None,
            fold_dir=str(self.fold_root),max_transfer_mib=128)
        def fail(command, **options):
            options['stdout'].write(b'interrupted archive')
            raise subprocess.CalledProcessError(255,command,stderr=b'fixture ssh connection error')
        with patch.object(recovery,'ROOT',self.repo), patch.object(recovery,'expected_contract',return_value=self.expected), \
             patch.object(recovery,'remote_script',return_value=b'fixture'), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(recovery.RecoveryDownloadError) as error:
                recovery.download(args,runner=fail)
        self.assertEqual(len(list((self.repo/'data/albedo-recovery').glob('*/inputs.tar.partial'))),1)
        self.assertFalse((self.source/'dynamic_ice').exists())
        log = next((self.repo/'data/albedo-recovery').glob('*/ssh.stderr.log'))
        self.assertEqual(log.read_bytes(),b'fixture ssh connection error')
        self.assertIn(str(log),str(error.exception))
        self.assertEqual(contract.read(log.parent/'failure.json')['returncode'],255)

    def test_ssh_stderr_is_visible_and_saved_without_corrupting_binary_stdout(self):
        log = self.root/'stderr.log'
        output = self.root/'binary-output'
        code = "import sys; sys.stderr.write('prompt: '); sys.stderr.flush(); value=sys.stdin.buffer.read(); sys.stdout.buffer.write(value); sys.stderr.write('ValueError: fixture failure\\n'); sys.exit(1)"
        with output.open('wb') as stream, contextlib.redirect_stderr(io.StringIO()) as console:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                recovery.stream_ssh([sys.executable,'-u','-c',code],input=b'\x00binary\xff',stdout=stream,stderr_log=log)
        self.assertEqual(output.read_bytes(),b'\x00binary\xff')
        self.assertIn('prompt: ',console.getvalue())
        self.assertIn('ValueError: fixture failure',log.read_text())
        self.assertEqual(error.exception.returncode,1)

    @unittest.skipUnless(HAS_RASTERS, 'NumPy/Rasterio needed for the real raster checks')
    def test_real_raster_scan_accepts_binary_and_rejects_unknown_land(self):
        directory = self.root / 'raster-inputs'
        shutil.copytree(self.ice_root, directory / 'dynamic_ice')
        with contextlib.redirect_stdout(io.StringIO()):
            result = recovery.verify_rasters(directory, self.ice, self.shared, self.expected)
        self.assertEqual(len(result), 39)
        path = directory / 'dynamic_ice/nested/cache_1000.tif'
        with rio.open(path, 'r+') as dst:
            a = dst.read(1); a[0,0] = 255; dst.write(a,1)
        with self.assertRaises(ValueError):
            recovery.verify_rasters(directory, self.ice, self.shared, self.expected)

    @unittest.skipUnless(HAS_RASTERS, 'NumPy/Rasterio needed for the complete offline pipeline')
    def test_full_offline_download_verify_rebuild_and_install(self):
        # Build a miniature repository and existing packages. The real builder
        # runs in a child process; only SSH transport is replaced.
        for name in ('build_data_packages.py', 'data_packages.py', 'albedo_input_contract.py', 'albedo_export_inputs.py'):
            shutil.copyfile(REPO / 'tools' / name, self.repo / 'tools' / name)
        engine = self.repo / 'workflows/sequential_reconstruction/engine'
        engine.mkdir(parents=True)
        shutil.copyfile(REPO / 'workflows/sequential_reconstruction/engine/ice.py', engine / 'ice.py')
        raster_grid = engine / 'source/utils/raster_grid.py'
        raster_grid.parent.mkdir(parents=True)
        shutil.copyfile(REPO / 'workflows/sequential_reconstruction/engine/source/utils/raster_grid.py',raster_grid)
        reference = self.repo / 'workflows/sequential_spatial_validation/engine/reference'
        self.write(reference / 'fold_reference.json', self.expected['fold_reference'])
        self.write(reference / 'spatial_fold_01.json', self.folds[1])
        pinned = {p: dict(bytes=(self.shared/p).stat().st_size, sha256=contract.sha(self.shared/p)) for p in builder.SHARED}
        self.write(engine / 'reference/historical-input-manifest.json', dict(files=pinned))
        self.write(self.repo / 'provenance/sources.json', dict(files={
            'workflows/sequential_spatial_validation/engine/reference/spatial_fold_01.json':
            dict(bytes=(reference/'spatial_fold_01.json').stat().st_size, sha256=contract.sha(reference/'spatial_fold_01.json'))}))
        self.write(self.repo / 'data-packages/raster_metadata.json', {'paleo/modern/all_ENVI_ALA_masked.tif':self.grid})
        for age in contract.AGES:
            for name in ('vote_counts_new.tif', 'band_classes_new.csv'):
                path = self.source / f'observer_labels/LCov_{age}' / name
                path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'fixture label input')
        existing = self.repo / 'data/packages/existing'
        post = existing / 'postprocessing'
        post.mkdir(parents=True)
        (post/'ne_50m_land.zip').write_bytes(b'fixture natural earth')
        (post/'ne_50m_land.source.json').write_bytes(b'{}')
        self.write(self.repo/'provenance/natural_earth_source.json', dict(bytes=(post/'ne_50m_land.zip').stat().st_size, sha256=contract.sha(post/'ne_50m_land.zip')))
        shared_files = [dict(path=p, source=str(self.shared/p), **r) for p,r in pinned.items()]
        post_files = [dict(path='postprocessing/'+p.name, source=str(p), bytes=p.stat().st_size, sha256=contract.sha(p)) for p in post.iterdir()]
        with contextlib.redirect_stdout(io.StringIO()):
            shared_entry, _ = builder.archive('shared-inputs','test-old',shared_files,[],self.output,self.repo/'data-packages',{})
            seq_entry, _ = builder.archive('sequential-inputs','test-old',post_files,[dict(path='folds/fold_00.json',required_by=['validation'])],self.output,self.repo/'data-packages',{})
        shutil.copyfile(self.repo/'data-packages/shared-inputs.manifest.json',self.shared/'manifest.json')
        self.write(self.repo/'data-packages/catalog.json',dict(schema_version=1,packages={'shared-inputs':shared_entry,'sequential-inputs':seq_entry}))
        real_run = subprocess.run

        def ssh_fixture(command, input, stdout, check):
            encoded = shlex.split(command[-1])[-1]
            return real_run([sys.executable,'-S','-B','-',encoded], input=input, stdout=stdout, stderr=subprocess.PIPE, check=check)

        def quiet_child(command, **kwargs):
            kwargs.setdefault('stdout', subprocess.PIPE); kwargs.setdefault('stderr', subprocess.PIPE)
            return real_run(command, **kwargs)

        original_download = recovery.download
        argv = ['recover_albedo_inputs.py','run','--ice-manifest',str(self.ice_root/'manifest.json'),
                '--fold-dir',str(self.fold_root),'--shared-inputs',str(self.shared),
                '--sequential-source',str(self.source),'--existing-package',str(existing),
                '--output',str(self.output),'--version','complete-test']
        with patch.object(recovery,'ROOT',self.repo), patch.object(builder,'ROOT',self.repo), patch.object(recovery,'expected_contract',return_value=self.expected), \
             patch.object(recovery,'download',side_effect=lambda args: original_download(args,runner=ssh_fixture)), \
             patch.object(subprocess,'run',side_effect=quiet_child), patch.object(sys,'argv',argv), \
             contextlib.redirect_stdout(io.StringIO()):
            recovery.main()
        catalog = contract.read(self.repo/'data-packages/catalog.json')
        self.assertEqual(catalog['packages']['shared-inputs'],shared_entry)
        manifest = contract.read(self.repo/'data-packages/sequential-inputs.manifest.json')
        self.assertTrue(manifest['complete']); self.assertEqual(manifest['missing'],[])
        self.assertIn('Sequential package: **complete**',(self.repo/'data-packages/MISSING_FILES.md').read_text())
        self.assertIn('complete-test',(self.repo/'data-packages/CURRENT_RELEASE.md').read_text())
        self.assertEqual(len(manifest['files']),123)
        self.assertTrue((self.repo/'data/packages/sequential-inputs-complete-test/manifest.json').exists())
        self.assertFalse((self.repo/'data/.albedo-recovery.lock').exists())
        done = contract.read(self.repo/'data-packages/albedo-recovery.json')
        self.assertTrue(done['complete']); self.assertEqual(done['remote_writes'],0)
        self.assertEqual(done['cluster_submissions'],0)
        import data_packages
        ready = data_packages.check_workflow('validation',self.repo/'data/packages',self.repo/'data-packages/catalog.json')
        self.assertTrue(ready['ready'])


if __name__ == '__main__':
    unittest.main()
