"""Raster grid comparisons with a tiny tolerance expressed in pixel units."""
from collections.abc import Mapping
import math
from affine import Affine
from rasterio.crs import CRS
import numpy as np

GRID_TOLERANCE_PIXELS = 1e-6


def _grid(source):
    if isinstance(source, Mapping):
        width, height = source['width'], source['height']
        crs, transform = source['crs'], source['transform']
    else:
        width, height = source.width, source.height
        crs, transform = source.crs, source.transform
    transform = transform if isinstance(transform, Affine) else Affine(*list(transform)[:6])
    crs = CRS.from_user_input(crs) if crs and str(crs) != 'None' else None
    return int(width), int(height), crs, transform


def max_corner_offset_pixels(reference, other):
    """Maximum corner displacement in reference pixels; includes accumulated scale drift."""
    width, height, _, expected = _grid(reference)
    _, _, _, actual = _grid(other)
    a = np.asarray(tuple(expected)[:6],dtype=np.float64)
    b = np.asarray(tuple(actual)[:6],dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return math.inf
    basis = np.array([[a[0],a[1]],[a[3],a[4]]])
    actual_basis = np.array([[b[0],b[1]],[b[3],b[4]]])
    if np.linalg.det(basis)==0 or np.linalg.det(actual_basis)==0:
        return math.inf
    delta = b-a
    offsets = np.array([[delta[0]*col+delta[1]*row+delta[2],
                         delta[3]*col+delta[4]*row+delta[5]]
                        for col,row in ((0,0),(width,0),(0,height),(width,height))])
    pixel_offsets = np.linalg.solve(basis,offsets.T).T
    return float(np.max(np.linalg.norm(pixel_offsets,axis=1)))


def grid_differences(reference, other, tolerance_pixels=GRID_TOLERANCE_PIXELS):
    if not math.isfinite(tolerance_pixels) or tolerance_pixels < 0:
        raise ValueError('Grid tolerance must be finite and nonnegative')
    width, height, crs, _ = _grid(reference)
    other_width, other_height, other_crs, _ = _grid(other)
    different = []
    if width != other_width: different.append('width')
    if height != other_height: different.append('height')
    if crs != other_crs: different.append('crs')
    if max_corner_offset_pixels(reference, other) > tolerance_pixels:
        different.append('transform')
    return different


def assert_aligned(reference, other):
    different = grid_differences(reference, other)
    if different:
        raise ValueError('Raster dimensions, CRS, or transform do not match: '+', '.join(different))
