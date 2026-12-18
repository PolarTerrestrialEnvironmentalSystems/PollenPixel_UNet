"""Select Rasterio's own bundled PROJ/GDAL data for this Python process."""
import importlib.util
import os
from pathlib import Path


def configure_rasterio_data():
    spec = importlib.util.find_spec('rasterio')
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError('Rasterio is required for local raster verification. Use the project Python environment.')
    package = Path(spec.origin).resolve().parent
    proj = package / 'proj_data'
    gdal = package / 'gdal_data'
    bundled_proj = (proj / 'proj.db').is_file()
    bundled_gdal = gdal.is_dir()
    # Set these before importing Rasterio: it initializes PROJ search paths on
    # import. A system PostGIS installation may otherwise take precedence.
    if bundled_proj:
        os.environ['PROJ_DATA'] = str(proj)
        os.environ['PROJ_LIB'] = str(proj)
    if bundled_gdal:
        os.environ['GDAL_DATA'] = str(gdal)
    import rasterio
    # Also handle callers that imported Rasterio before entering verification.
    if bundled_proj:
        setter = getattr(rasterio.env, 'set_proj_data_search_path', None)
        if setter is not None:
            setter(str(proj))
    if bundled_gdal:
        rasterio.env.set_gdal_config('GDAL_DATA', str(gdal))
    return dict(rasterio=rasterio.__version__, bundled_proj=bundled_proj,
                proj_data=str(proj) if bundled_proj else os.environ.get('PROJ_DATA'),
                bundled_gdal=bundled_gdal)
