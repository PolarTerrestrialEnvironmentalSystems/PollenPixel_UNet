# Authorized D batch: 1000–16500 BP

After completion, the user requested moving the 32 processed maps into a
separate directory with their original downloaded filenames. Their current
location is `predictions/sequential_BD_postprocessed/D/`, without the
`_icewater` suffix. The user's final requested naming convention is
`landcover_LCov1000_predicted.tif` (unpadded numeric age; no inference suffix).
Byte hashes were verified before and after the move and renaming.
`predictions/sequential_BD_postprocessed/postprocessing_manifest.json` maps old
paths to current paths. The original frozen audit/receipts remain in the batch
directory below, with `maps_relocated.json` recording the new location.

On 16 December 2026 the user requested combined ice/water postprocessing for the
already downloaded results. This explicitly supersedes waiting for all ages or
including B. Only the 32 verified D Gaussian overlap-128 predictions are selected.

Input manifest: `predictions/sequential_BD/prediction_manifest_D_recovery.json`.
Original maps: `predictions/sequential_BD/D/`.
New output: `predictions/sequential_D_ice_water_NE50m_1000_16500_final/D/`.
Derived filenames end in `_predicted_icewater.tif`.

Ice 220 retains original dynamic/ALA ice and adds the corrected age-specific
label ice. Positive class-220 votes must strictly exceed every other individual
class; ties/nondominant positive ice stop processing. Ice overrides water.
Existing water-mask pixels inside the Natural Earth land domain become 210;
outside become nodata 255. Other modelled land remains unchanged.

The requested website link returned HTTP 406. The same named Natural Earth
dataset was downloaded from `https://naciscdn.org/naturalearth/50m/physical/ne_50m_land.zip`.
The archive reports version 4.1.0; its hash, original URL and resolved URL are
saved in `predictions/water_postprocessing/source/ne_50m_land.source.json`.
Land-domain rasterization uses pixel centers and fills interior rings so lake
holes can be terrestrial water. This is a static modern coastline.

Corrected raw labels are read directly from the original UNC source and never
staged locally. Fiona 1.10.1 was installed in `.water-postprocess-runtime`;
NumPy/Rasterio reuse `.analysis-packages`. Eight policy tests and a synthetic
end-to-end subset plan/application passed; see `ice-water-available-validation.json`.

Planning freezes hashes for original maps, water, raw labels, CSV mappings,
Natural Earth source, derived masks and code in `water_plan.json`.
Application writes new copies and verifies every output pixel. Final counts,
output hashes and completion are recorded in `water_completed.json`.
Original maps, confidence, checkpoints, training feedback and fold scores are
untouched. Label-assisted ice is an export prescription, not independent
validation performance.

The original full-sequence mode remains available. The approved available-D mode
uses `plan --setups D --available-completed --manifest` with the D recovery
manifest. Later ages need a new frozen batch/output directory; duplicate or
partially started batches are not silently overwritten or retried.

Initial audits were stopped after identifying repeated tile decoding and slow
random network access; no map copies had been written there. Those incomplete
audits remain in the unsuffixed and `_verified` directories. The final run
streams each compressed label raster into RAM only, uses source-sized tiles and
four independent readers, and writes into the separate `_final` directory above.
No raw label raster is saved or staged locally.

Actual writing uses `apply_striped.py` with the sealed plan. This execution
adapter calls the exact frozen `correct_block` classification function, caches
categorical arrays in RAM, and processes bounded full-width 512-row stripes.
It checks the original per-map audit counts, reopens and verifies every output
pixel, and records its own script hash in addition to the planner/kernel hashes.
The original and striped writers produced identical pixel values in a synthetic
test spanning several stripe boundaries, including a float32 row-striped water
source. See `striped-ice-water-validation.json`.
