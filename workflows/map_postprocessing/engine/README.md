# Combined ice + freshwater postprocessing

**Update, 16 December 2026:** the user authorized execution for the already
downloaded D predictions. The earlier wait-for-complete-B/D requirement and
execution hold below are superseded for that selected D batch. Current scope,
validation and source details are in [D_BATCH.md](D_BATCH.md). Completion is
determined by the batch's `water_completed.json` receipt.

## Historical design and original execution hold (superseded for this D batch)

Prepared at the user's request. **No code, tests, compilation, downloads, mask
generation or map transformation for this combined tool have been run.** The
Natural Earth ZIP has not been downloaded or inspected. This code is unvalidated
and awaits a new explicit instruction before any execution.

## Timing and purpose

Run only AFTER both reconstruction chains have completed every age from
1,000 through 20,000 BP at 500-year steps, and their final Gaussian overlap-128
maps have been exported/downloaded. The `plan` command rejects an input export
unless all 39 ages for B and all 39 for D are present: 78 original maps total.
It does not monitor the cluster or automatically start when a chain finishes.

This is a presentation/export pass over NEW COPIES of the finalized predictions.
It never changes model training, checkpoints, optimizer state, live inputs,
sequential feedback, original inference receipts or validation metrics. It does
not retroactively remove the additional label-ice pixels from training/Dice or
replace predecessors used by the already trained chains.

## Combined rule and precedence

For each age:

`FINAL_ICE = ORIGINAL_PRESCRIBED_ICE OR AGE_SPECIFIC_LABEL_ICE`.

The original finalized map's code-220 pixels already represent the registered
dynamic ice OR fixed original `ALA_reclass.tif == 220`. Preserving those original
220 pixels and adding label ice therefore implements:

`dynamic ice OR original modern ALA ice OR corrected age-specific label ice`.

No ICEM masks or model inference are regenerated.

The final classification order is:

1. **Expanded prescribed ice -> 220**, over the entire grid, including water.
2. **Freshwater -> 210**: existing `water_mask.tif == 1` pixels inside the Natural
   Earth continental/island land domain, excluding final ice.
3. **Ocean -> 255/NoData**: existing water-mask pixels outside that land domain,
   excluding final ice.
4. **Original modelled land stays unchanged**, except newly prescribed label ice.
   Existing learned 210 predictions on modelled land are retained.

The GeoTIFF nodata remains 255. Freshwater 210 and prescribed ice 220 remain valid
class values. Neither confidence rasters nor invented model probabilities are
produced for these imposed categories. Original confidence files belong to the
original maps, not these adjusted copies.

## Age-specific corrected label ice

Read `LCov_AGE/vote_counts_new.tif` and matching `band_classes_new.csv` from the
corrected source, directly in place. Do not copy/stage raw label rasters locally.
Band lookup is by class CODE, including float strings such as `220.0`, never by
an assumed band position.

The confirmed expectation is that prescribed ice is a clear majority in the
labels. The implementation uses the historical majority/argmax convention:
**positive class-220 votes strictly exceed every other individual class**.
Tied or non-dominant positive ice votes stop processing for clarification rather
than being silently included/excluded. It reports unanimous ice, mixed but
dominant ice, and dominant ice that is not over half of all votes, so the exact
meaning of "majority" is auditable. This is raw voting with no pseudocounts or
ecological smoothing.

All prescribed label ice is included even where the observation-mask band is not
positive, because it is a prescription rather than an observer-coverage filter.
Such pixels are counted explicitly. This policy applies over water as well as
land. It creates a new binary label-ice mask for each age, reused by B and D.

The label-root default is the corrected UNC source already used for read-only
analysis:

```text
\\dmawi.de\potsdam\data\isipd\bioing\user\lschild\landcover_recon\pixel_flow_code\landcoverchange_redo\observer_labels
```

An explicit `--label-root` may name the matching corrected directory on another
system. Never substitute the older `landcoverchange/observer_labels` directory.
On Albedo, the corrected source is
`/albedo/work/projects/p_landcoverUNET/unet/data/observer_labels_corrected_20261210`.

For spatial-validation outputs, label-derived ice is a **label-assisted
postprocessing prescription**. Do not count the imposed ice as an independent
model prediction or replace the original fold scores with scores that include
this prescription. This initial tool accepts the downloaded flat B/D export;
fold output exports would need their own explicit input adapter.

## Natural Earth water separation

Use the user-selected dataset:
https://www.naturalearthdata.com/http//www.naturalearthdata.com/download/50m/physical/ne_50m_land.zip

Source documentation:
https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/

Natural Earth describes land polygons including major islands, derived from its
10m coastline. **50m is 1:50 million map scale, NOT 50-metre pixel resolution.**
RECCAP2 is superseded and is not an input. There is no ocean-connectivity step.

Rasterize the polygons onto the exact original prediction grid/CRS using pixel
centers (`all_touched=False`). Fill polygon interior rings for the LAND DOMAIN
so inland lakes represented as holes are not automatically called ocean. Only
the existing water mask identifies actual water, so this cannot create water on
modelled vegetation. This explicit convention and the source geometry should be
reviewed before execution. The number of filled rings is recorded.

This is a static modern coastline at every age, not palaeoshoreline or lake-history
reconstruction. Generalized coastlines can differ from the fine water mask;
review the audit and mask before authorizing corrected-map creation.

## Files and stage separation

Default original inputs:

- `predictions/sequential_BD/B/` and `D/`: 78 final Gaussian128 maps.
- `predictions/sequential_BD/prediction_manifest.json`: original size/SHA receipts.
- `pure-legacy-10000-bundle/inputs/paleo/modern/water_mask.tif`.
- `predictions/water_postprocessing/source/ne_50m_land.zip`.
- Corrected raw labels read directly from the source above, never staged locally.

NEW output root:
`predictions/sequential_BD_ice_water_NE50m/`.

Flat setup directories and explicitly derived names, for example:
`B/landcover_LCov01000_gaussian_overlap128_predicted_icewater.tif`.

`plan` requires a new output directory. It verifies all original predictions
against their export receipts, requires the full two-chain age sequence, builds
one Natural Earth land-domain mask and 39 age-specific binary label-ice masks,
and audits expected per-map water/ice changes. It freezes source ZIP, water,
raw-label, CSV, derived-mask, input-manifest, map and code hashes in
`water_plan.json` with its SHA seal. **No corrected prediction is written.**
This may read a substantial volume of raw labels over the network, once per age
for mask preparation plus hashing, without downloading/staging them.

`apply` is a distinct, later command requiring that reviewed plan. It rechecks
every frozen input/code hash, writes new map copies, reopens and verifies every
output pixel, and writes `water_completed.json` with source and output receipts.
Tags identify the expanded ice as label-assisted and the maps as export copies,
not feedback or independent evaluation products. Counts include original ice,
additional label ice on land/water, final ice, imposed freshwater, retained ocean
and changed pixels. Existing color tables are preserved when present.

Duplicate/partial output guards prevent overwrites and silent retries. Do not
edit the code or inputs after planning. Original code/data/runs remain unchanged.

## Execution remains on hold

Dependencies: Python 3.11+, NumPy, Rasterio, Fiona with ZIP/shapefile support.
Nothing has been installed or compatibility-tested for this combined tool.
`--package-dir` can select an existing local package directory. The cluster shared
environment must not be modified for this task.

Do not run the following merely because the files are prepared. Execution needs
a new user instruction. Downloading the selected ZIP is also on hold. If its URL
does not resolve, establish the exact official source before proceeding; there
is no automatic dataset/URL substitution.

### FUTURE LOCAL WINDOWS POWERSHELL — plan/audit only

After both chains finish, all 78 originals are downloaded, the chosen ZIP is
present, and execution is authorized:

```powershell
$projectRoot = 'C:/Users/lschild/Documents/ChatGPT/HPC set up'
$taskPython = 'C:/Users/lschild/AppData/Local/Programs/Python/Python312/python.exe'
& $taskPython "$projectRoot/freshwater210-postprocess/water_postprocess.py" --package-dir "$projectRoot/.analysis-packages" plan
```

Review the new `water_plan.json`, Natural Earth land domain, 39 derived label-ice
masks and per-map counts. A later separate map-writing command would be:

```powershell
& $taskPython "$projectRoot/freshwater210-postprocess/water_postprocess.py" --package-dir "$projectRoot/.analysis-packages" apply --plan "$projectRoot/predictions/sequential_BD_ice_water_NE50m/water_plan.json"
```

Prepared tests in `test_water_postprocess.py` cover expanded ice over model land,
freshwater and ocean; original-ice preservation; unchanged model land and learned
210; class-code alignment; ice vote ambiguity; mask validity; lake-hole domain
handling; and safe output paths. **They have not been executed.** No script
compilation, map processing, training, job submission/cancellation or source-data
mutation has been performed for this combined tool.
