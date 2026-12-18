# Suggested Zenodo title

Input data for PollenPixel U-Net palaeo-land-cover reconstruction and spatial validation, 1,000–20,000 years BP

# Suggested Zenodo description

This dataset provides the gridded inputs and supporting files for the PollenPixel
U-Net palaeo-land-cover reconstruction workflow. It supports a sequential
reconstruction from 1,000 to 20,000 years before present (BP), in 500-year
increments, and three separate sequential spatial-validation folds. The
companion code also provides an independent 5,000-year BP snapshot example.

The data are distributed in two ZIP archives:

**1. Shared inputs — `shared-inputs-2026-12-18-v1.zip` (3.47 GB)**

Five files used across the workflows: a twelve-band environmental predictor
raster containing CHELSA climatic variables and ETOPO1 elevation; the original
modern land-cover map; a binary water mask; historical predictor-normalization
statistics; and the land-cover class-distance matrix. This package is also
required for the smaller 5 ka snapshot example, whose age-specific example
inputs are included in the companion code repository.

**2. Sequential reconstruction and validation inputs — `sequential-inputs-albedo-complete-v1.zip` (730 MB)**

123 files comprising corrected observer-vote rasters and matching class-band
mapping CSVs for all 39 ages; 39 age-specific dynamic-ice masks and their original
manifest; the three original spatial-fold files defining training, validation,
test and buffer areas; and the Natural Earth land dataset and source metadata
used for final ice/freshwater/ocean export processing.

The raster inputs share an aligned EPSG:4326 grid of 18,000 columns by 8,280 rows,
at approximately 10 arc-seconds resolution. Original raster values, file bytes
and class-band mappings are preserved. Each archive includes a machine-readable
manifest with file sizes and SHA-256 checksums. The companion code provides
download, integrity-verification and installation commands.

These archives contain model inputs rather than trained model checkpoints or a
complete collection of reconstructed output maps. Fresh sequential runs generate
their own checkpoints and predecessor predictions. Spatial-validation workflows
calculate normalization and class statistics separately within each fold's
training area.

Companion code: https://github.com/PolarTerrestrialEnvironmentalSystems/PollenPixel_UNet
