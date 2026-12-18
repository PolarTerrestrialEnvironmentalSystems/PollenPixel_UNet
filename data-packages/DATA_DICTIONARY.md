# Data dictionary for the input packages

The original aligned study grid is 18,000 columns × 8,280 rows in EPSG:4326,
approximately 10 arc-seconds per pixel. Exact transforms, dtypes, nodata and
embedded descriptions are in [raster_metadata.json](raster_metadata.json).
File bytes are preserved; package assembly performs no raster transformations.

## Shared inputs

| Path | Meaning |
|---|---|
| `paleo/modern/all_ENVI_ALA_masked.tif` | Twelve predictor bands, kept in their original order below. |
| `paleo/modern/ALA_reclass.tif` | Original modern categorical land-cover anchor/input. Embedded source description: `C3S-LC-L4-LCCS-Map-300m-P1Y-2020-v2.1.1`. |
| `paleo/modern/water_mask.tif` | Binary registered water mask: 1 water, 0 land. |
| `history/climate_stats.npz` | Original 12-element `mean`/`std` normalization arrays for production and snapshots. Fold workflows recompute training-only normalization. |
| `helpers/LC_complete.csv` | Original class-distance matrix. D retains the supporting input even though distance loss and ecological smoothing are off. |

Predictor descriptions read directly from the original GeoTIFF:

| Band | Embedded description |
|---:|---|
| 1 | CHELSA_bio1_1981-2010_V.2.1 |
| 2 | CHELSA_bio10_1981-2010_V.2.1 |
| 3 | CHELSA_bio11_1981-2010_V.2.1 |
| 4 | CHELSA_bio12_1981-2010_V.2.1 |
| 5 | CHELSA_bio18_1981-2010_V.2.1 |
| 6 | CHELSA_bio19_1981-2010_V.2.1 |
| 7 | CHELSA_bio4_1981-2010_V.2.1 |
| 8 | CHELSA_bio7_1981-2010_V.2.1 |
| 9 | CHELSA_gdd0_1981-2010_V.2.1 |
| 10 | CHELSA_gdd10_1981-2010_V.2.1 |
| 11 | CHELSA_gdd5_1981-2010_V.2.1 |
| 12 | ETOPO1_Ice_g_geotiff |

These are source identifiers, not newly inferred units or transformations.
Full upstream citations, units/scaling and redistribution terms should be
confirmed against the manuscript's source documentation before publication.

## Sequential inputs

`observer_labels/LCov_AGE/vote_counts_new.tif` stores raw votes by class plus the
observation-mask band. Read `band_classes_new.csv` to map 1-based band indices
to class codes; never assume a band position across files. All 39 transferred
rasters have 15 vote bands and mask band 16, verified against their CSV schemas.
The mask is positive for observed pixels.

The nonice output codes are 50, 65, 75, 85, 90, 105, 125, 130, 140, 155, 165,
180, 205 and 210. Ice 220 is prescribed, not learned. Masked water/ocean receives
255/nodata in raw predictions; confidence is -1 on prescribed ice/masked water.
CSV code sets and ordering are checked during preparation. The complete semantic
class legend should accompany the final author-approved data citation.

`folds/fold_00.json` through `fold_02.json` define the original train, validation,
permanent test and buffer geography. They do not provide D's current class weights
or normalization. Fold statistics are calculated from each fold's training scope.
The distributed source JSON bytes are preserved from Albedo. Metadata may differ
from older archived copies while the geometry matches; the middle fold matches
the archived geometry fingerprint and all three source geometries are recorded
in the completed-recovery provenance.

`dynamic_ice/manifest.json` binds each cached binary mask to its original source,
age, grid and hash. Thresholding/alignment policy and actual filenames must come
from that manifest. The full workflows add original modern-map ice to each mask.
The standalone snapshot's recovered prescribed-ice mask is already in the repo;
it is not substituted for the missing dynamic cache.

`postprocessing/ne_50m_land.zip` is the frozen Natural Earth 1:50-million land
dataset version 4.1.0; the adjacent source JSON records its URLs and checksum.
It is a static modern land-domain input used only for the final export layer.
It does not represent a 50-metre raster or palaeoshoreline reconstruction.
