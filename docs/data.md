# Inputs for the manuscript workflows and smaller examples

Prepared archives, download/verification commands and exact inventories are in
[data-packages/](../data-packages/README.md). The shared package is complete.
The pre-recovery sequential v2 archive includes 81 available files, covering all
39 corrected observer-label ages. Current availability is recorded in
[the release summary](../data-packages/CURRENT_RELEASE.md) and
[exact missing-input list](../data-packages/MISSING_FILES.md). The
[Albedo recovery command](albedo_recovery.md) is prepared to retrieve the original
ice/fold inputs and rebuild a complete archive. Public URLs are not yet assigned;
local archive installation is supported now.

## Full sequential reconstruction and spatial validation

The [production D chain](../workflows/sequential_reconstruction/README.md) and
[three spatial-validation chains](../workflows/sequential_spatial_validation/README.md)
require the original registered data:

- Corrected observer votes and matching class CSV for every age from 1,000 to
  20,000 BP at 500-year increments: 39 `LCov_AGE/` directories.
- Twelve-band `all_ENVI_ALA_masked.tif`, original `ALA_reclass.tif` and
  `water_mask.tif` on the same grid, plus the historical `climate_stats.npz`
  and `LC_complete.csv` supporting files.
- Verified dynamic-ice cache and manifest for all 39 ages. The engines combine
  dynamic ice with original modern-map ice; missing ages are not extrapolated.
- For validation, all three original fold layouts (`fold_00.json`, `fold_01.json`,
  `fold_02.json`) with their original shared test geography and buffers.

Production retains the historical global predictor normalization. Validation
computes training-only normalization/statistics separately for each fold.
Class bands are aligned by code and all corrected-label nonice classes are
retained. Engine preparation checks source identities, grids and schema.

A fresh complete chain starts at 1 ka and generates its own later checkpoints,
predictions and confidence. It needs no previously trained model. Exact replay
of completed manuscript runtimes additionally requires their saved plans,
receipts, final checkpoints and recorded software environment.

All 39 corrected observer-label ages are in the sequential v2 ZIP. Original
dynamic ice and folds 00/02 are the inputs targeted by the Albedo recovery script;
their current availability is in the release summary. A locked original
environment remains a separate release task. Large data should be supplied
through a separate research archive with a stable identifier and linked here.
The shared predictor alone is about 3.4 GB. Store local data under `data/`, which
is ignored by Git.

## Standalone 5 ka snapshot

See [the snapshot guide](../examples/snapshot_5ka/README.md). Its corrected
26 MB vote raster, class CSV and frozen prescribed-ice mask are included in
`examples/snapshot_5ka/data/`. It requires only the five shared inputs listed
in that guide, with no preceding map, confidence or trained checkpoint.

The shared files are available in the parent workspace at
`pure-legacy-10000-bundle/inputs/`; their locations are recorded in
`provenance/local_input_inventory.json`. The historical package's unrelated
labels and checkpoints are not snapshot dependencies.

## Replay of the completed production 5 ka result

See [the sequential-age replay guide](../examples/sequential_5ka_replay/README.md).
Unlike a fresh snapshot, retraining that sequential age requires its D 4.5 ka
checkpoint, Gaussian128 prediction and confidence. Inference-only replay also
needs its final D 5 ka weights. Those weights/confidence and the frozen runtime
plan still need transfer from the original production run.

`tools/single_age.py export` packages that runtime with byte counts, SHA-256
receipts and portable references. Its export destination must be new and outside
the source runtime. Verification uses Python's standard library. The completed
package directory can be archived separately, with `package.json` as its index.
The tool does not upload data or assign an archive identifier.

The raw/final production reference maps and masks in
`examples/sequential_5ka_replay/data/` support a complete final-map export replay
without neural-network training. Older 5 ka checkpoints from other experiments
must not replace production D weights.
