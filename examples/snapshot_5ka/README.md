# Standalone D snapshot at 5 ka

The snapshot starts from fresh random weights and fresh AdamW. Both categorical
inputs use the original modern map; anchor confidence is the declared constant
1 on valid ice-free modern land, otherwise -1. It uses no earlier reconstruction
or trained checkpoint. There are exactly 1500 optimizer updates, with the original
snapshot sparse-budget reduction disabled, and final-step weights are retained.
All six optimized D parameters, loss, targets, augmentation, one-hot encoding
and Gaussian prediction settings come from the byte-preserved snapshot engine.

This is the independent D snapshot design already implemented in the sensitivity
workflow. The new command prepares just the normal-label 5 ka fit. Its exploratory
seeded 90/10 tile split and historical global predictor normalization do not
constitute spatial holdout validation. Its results need not equal the sequential
production map or the spatial fold maps.

## Shared inputs outside Git

The complete shared-input ZIP is prepared. Follow the
[package installation guide](../../data-packages/README.md), then use
`--historical-inputs data/packages/shared-inputs` from the repository root.
No source-server mount or parent-workspace directory is needed after installation.

Supply a directory with these five files and this layout:

```text
shared-inputs/
  paleo/modern/all_ENVI_ALA_masked.tif
  paleo/modern/ALA_reclass.tif
  paleo/modern/water_mask.tif
  history/climate_stats.npz
  helpers/LC_complete.csv
```

All five are checked against the historical source SHA-256 receipts, and their
grid, bands and categorical values are validated. These files are already
available in the parent workspace at `pure-legacy-10000-bundle/inputs/`. The large
predictor raster is not committed to Git. Copy only these shared inputs when
preparing a public data archive; the older package's historical labels and
checkpoints are not snapshot dependencies.

The corrected 5 ka labels and class CSV are included in `examples/snapshot_5ka/data/`. The
standalone prescribed ice mask is also included. It recovers the *prescribed*
220 pixels in the frozen raw D output, where 220 is excluded from learned output
classes. It uses no learned vegetation classes and excludes the additional
label-assisted export ice. This preserves the existing effective dynamic OR
modern ice without reconstructing the original NetCDF cache. The derivation,
source hash and pixel count are in `provenance/snapshot_ice.json`.

## Commands

From the new repository root:

```bash
python examples/snapshot_5ka/run.py prepare --historical-inputs /path/to/shared-inputs --suite runs/5ka-snapshot
python examples/snapshot_5ka/run.py preflight --suite runs/5ka-snapshot
python examples/snapshot_5ka/run.py run --suite runs/5ka-snapshot --device cuda
```

For the current Windows workspace, the prepare command is:

```powershell
python examples/snapshot_5ka/run.py prepare --historical-inputs ../pure-legacy-10000-bundle/inputs --suite runs/5ka-snapshot
```

Preparation writes a frozen plan, input hashes, anchor confidence, eligible
windows and partition. The CPU preflight performs a real base-64 U-Net
forward/backward on a crop from the actual prepared data, without optimizer
updates. `run` requires that preflight. Existing run directories are protected
against accidental overwriting. Preparation and preflight do not start training.
The portable launcher uses zero DataLoader worker processes because the archived
dataset class is dynamically defined and cannot be pickled by Windows/spawn
workers. Training settings and optimizer update count are unchanged.

The trained checkpoint is at:

```text
runs/5ka-snapshot/results/D_swept_onehot/training/unet_LCov5000_chain_final.pt
```

The primary map/confidence are under:

```text
runs/5ka-snapshot/results/D_swept_onehot/inference/gaussian_overlap128/
```

Use a suitable GPU for the full fit. The full-grid inference allocation includes
about 9 GB for averaged probabilities plus model/input/temporary arrays. The
original production jobs requested 64 GB host RAM. The local verification does
not claim a completed 1500-update scientific fit or a new snapshot output map.
