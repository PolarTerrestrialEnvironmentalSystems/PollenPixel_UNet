# PollenPixel U-Net — manuscript code

Version D palaeo-land-cover reconstruction, with a **5,000 years BP** example.
This is a new repository assembled from the code used for the December 2026 D
reconstruction. The historical trainer and scientific adapters are preserved
byte for byte. The primary example trains a standalone 5 ka snapshot from fresh
weights and the modern-map anchor. A separate tool replays the sequential run.

## Included

- `workflows/production/`: original sequential map-production engine. It also
  contains B for provenance; the example tools accept **D only**.
- `workflows/spatial_validation/`: three D spatial holdout chains, their
  training-only normalization/statistics and evaluation implementation.
- `workflows/sensitivity/`: independent D snapshots with normal/reduced labels.
- `workflows/postprocessing/`: final prescribed ice and Natural Earth freshwater
  export processing.
- `examples/5ka/`: original D Gaussian128 map and final postprocessed map, with
  source hashes, corrected observer votes and the frozen export masks.
- `tools/single_age.py`: export, verify and replay a completed 5 ka production
  runtime with its exact inputs and predecessor weights.
- `tools/snapshot_5ka.py`: prepare, check and train a fresh D snapshot without
  any historical checkpoint or predecessor prediction/confidence.

See [methods](docs/methods.md), [data requirements](docs/data.md) and
[source provenance](provenance/sources.json).

## Install

Use Python 3.11 or 3.12 in a separate environment. Install a PyTorch build suitable
for your GPU, followed by:

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
python -m unittest discover -s tests -v
```

Dependencies are an import inventory, not the original Albedo environment lock.
Record your Python, CUDA and library versions with any new result. Full-grid
inference uses substantial RAM (the probability cube alone is about 9 GB).
The production allocation used one A100 and 64 GB host RAM.

## Train the standalone 5 ka snapshot

Provide the five shared inputs listed in [the snapshot guide](docs/snapshot.md).
No 4.5 ka files or 5 ka trained checkpoint are needed:

```bash
python tools/snapshot_5ka.py prepare --historical-inputs /path/to/shared-inputs --suite runs/5ka-snapshot
python tools/snapshot_5ka.py preflight --suite runs/5ka-snapshot
python tools/snapshot_5ka.py run --suite runs/5ka-snapshot --device cuda
```

The run trains the real base-64 D U-Net for 1500 optimizer updates with fresh
AdamW, modern map in both categorical inputs, and the included corrected 5 ka
observer votes. It writes the final checkpoint and four map/confidence pairs;
`gaussian_overlap128` is the primary output. This independent snapshot will
generally differ from the sequential manuscript map supplied as a reference.
Preparation and real-input CPU forward/backward passed locally; the prepared
run is at `runs/5ka-snapshot/` (ignored by Git). The full fit has not been started.

## Replay the original sequential 5 ka run

The 5 ka run is a continuation from **4.5 ka**. Observer labels alone cannot
reproduce it. Export its completed production runtime on a machine that has all
of its inputs, the 4.5 ka predecessor checkpoint, and its final 5 ka checkpoint:

```bash
python tools/single_age.py export --runtime /path/to/chains/D_swept_onehot/5000 --destination /data/unet-5ka
python tools/single_age.py verify --package /data/unet-5ka
python tools/single_age.py infer --package /data/unet-5ka --output runs/5ka-inference --device cuda
```

`infer` reuses the saved final 5 ka weights and reproduces the unadjusted
Gaussian probability average with overlap 128 and sigma 64. To rerun training
from the saved 4.5 ka weights, with fresh AdamW:

```bash
python tools/single_age.py train --package /data/unet-5ka --output runs/5ka-training --device cuda
```

Training preserves the saved windows, class schema, statistics and random
partition; it produces the four original inference variants. Floating point
results can vary across hardware/software environments. `compare` checks raster
grid and pixel values against the included unadjusted reference:

```bash
python tools/single_age.py compare --actual runs/5ka-inference/inference/landcover_LCov5000_predicted.tif --expected examples/5ka/landcover_LCov5000_raw.tif
```

The final ice/water-adjusted map requires the separate export processing step;
its imposed categories are not model probabilities or sequential feedback.
This part of the 5 ka workflow is runnable using only the included files:

```bash
python tools/postprocess_5ka.py --output runs/5ka-export/landcover_LCov5000_final.tif
```

It uses the original policy kernel and checks every output pixel against the
included final reference map. Raw observer votes and the matching class CSV are
included under `examples/5ka/observer_labels/LCov_5000/`; the label-ice mask is
already derived from that source.

## Data and repository size

Large inputs belong in `data/` (ignored by Git) and eventually in a research data
archive with a stable identifier. A single-age package still contains a 3.4 GB
predictor raster, observer votes, confidence and checkpoints.
Do not split these into Git commits just to evade file limits. The repository
includes the 26 MB 5 ka vote raster, reference maps and masks; the complete input
archive is separate. Every repository file is below the project's 45 MiB limit.

**Current completeness:** code, 5 ka labels, reference maps and export masks are
included, and the final export can be replayed locally.
The standalone snapshot uses the available shared predictors and modern map
and does not require the missing sequential checkpoints. The 3.4 GB predictor
and 34 MB modern map remain outside this Git repository.
For replay of the original sequential map, exact D predecessor weights and
confidence and the final D checkpoint must still be transferred from the
production run. No complete sequential D replay has been claimed. Older 5 ka checkpoints
from other experiments must not be substituted.

Publication still needs an author-selected code license, dataset redistribution
terms, manuscript citation and a stable data-archive identifier. No license or
external repository has been created on the authors' behalf.
