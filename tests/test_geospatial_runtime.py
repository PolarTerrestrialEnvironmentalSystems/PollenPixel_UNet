"""Test a fresh process with conflicting system GIS environment variables."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
spec = importlib.util.find_spec('rasterio')
BUNDLED = spec is not None and (Path(spec.origin).parent / 'proj_data/proj.db').is_file()


@unittest.skipUnless(BUNDLED, 'Rasterio wheel with bundled PROJ needed')
class GeospatialRuntimeTests(unittest.TestCase):
    def test_conflicting_postgis_paths_are_overridden_in_current_process_only(self):
        code = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
from geospatial_runtime import configure_rasterio_data
runtime = configure_rasterio_data()
from rasterio.crs import CRS
assert CRS.from_epsg(4326).to_epsg() == 4326
assert runtime['bundled_proj']
assert os.environ['PROJ_LIB'] == runtime['proj_data']
print(json.dumps(runtime))
"""
        env = os.environ.copy()
        invalid = str(TOOLS / 'nonexistent-postgis-proj')
        env.update(PROJ_DATA=invalid, PROJ_LIB=invalid, GDAL_DATA=invalid)
        result = subprocess.run([sys.executable, '-c', code, str(TOOLS)], env=env,
                                capture_output=True, text=True, check=True)
        self.assertTrue(json.loads(result.stdout)['bundled_proj'])
        self.assertEqual(env['PROJ_LIB'], invalid)


if __name__ == '__main__':
    unittest.main()
