# PollenPixel U-Net — manuscript workflows

This repository contains the version D workflows used for the manuscript:
the full sequential land-cover reconstruction and three separate sequential
spatial-validation chains. A standalone 5 ka snapshot is provided as a smaller
example. The historical scientific engines are preserved byte for byte.

| Directory | Purpose |
|---|---|
| [workflows/sequential_reconstruction/](workflows/sequential_reconstruction/README.md) | Main D production chain: 1,000–20,000 BP, 39 ages. |
| [workflows/sequential_spatial_validation/](workflows/sequential_spatial_validation/README.md) | Three D fold-specific chains: 39 ages per fold, 117 fits. |
| [workflows/map_postprocessing/](workflows/map_postprocessing/README.md) | Final prescribed ice/freshwater export processing. |
| [examples/snapshot_5ka/](examples/snapshot_5ka/README.md) | Smaller independent 5 ka fit, with fresh weights and a modern-map anchor. |
| [examples/sequential_5ka_replay/](examples/sequential_5ka_replay/README.md) | Reference production maps and optional replay of one sequential age. |

## Main manuscript workflows

Start with the [sequential reconstruction guide](workflows/sequential_reconstruction/README.md)
and [spatial-validation guide](workflows/sequential_spatial_validation/README.md).
Both advance from 1,000 to 20,000 BP in 500-year increments. Later ages load their
own chain's preceding final weights and Gaussian128 map/confidence, with a fresh
AdamW optimizer at each age. The validation chains use their own fixed geography,
training-only normalization/statistics and predecessor outputs. They never use
production-chain weights or predictions.

The production engine was originally packaged with B and D. Its source is
retained for provenance; the main guide and `submit_d.py` select only D for
training. The validation engine contains the three D folds.

See [methods](docs/methods.md), [input requirements](docs/data.md) and
[source provenance](provenance/sources.json). Exact reproduction requires the
original source inputs, corrected labels for all 39 ages, cached dynamic ice
and original fold layouts. All required input data are now available in the two
prepared ZIP archives, outside Git. A verified original software-environment
archive remains a separate release task; a complete sequential model rerun has
not been performed locally.

## Smaller snapshot example

The [5 ka snapshot](examples/snapshot_5ka/README.md) needs no preceding timeslice
or trained checkpoint. From the repository root:

```bash
python examples/snapshot_5ka/run.py prepare --historical-inputs data/packages/shared-inputs --suite runs/5ka-snapshot
python examples/snapshot_5ka/run.py preflight --suite runs/5ka-snapshot
python examples/snapshot_5ka/run.py run --suite runs/5ka-snapshot --device cuda
```

Its 5 ka observer labels and prescribed ice are included. Five shared predictor,
modern-map and supporting files remain external. Preparation and a real-data
base-64 U-Net CPU forward/backward passed locally; the 1,500-update fit has not
been started. This independent example generally produces a different map from
the sequential manuscript reconstruction.

## Environment and checks

Use Python 3.11 or 3.12 and a separate environment. Install a PyTorch build suitable
for your GPU, followed by:

```bash
python -m pip install -r requirements.txt
python tools/check_repository.py
python -m unittest discover -s tests -v
```

`requirements.txt` is an import inventory, not the original Albedo environment
lock. Record Python, CUDA and dependency versions for new runs. Original jobs
requested one A100 and 64 GB host RAM per fit; the full-grid probability cube
alone uses about 9 GB. Archived cluster launchers include original account and
environment paths; review those for your system before submission.

## Data packages and availability

Two published ZIP packages and checksum manifests are available. See the
[installation/download guide](data-packages/README.md) and
[exact missing-file list](data-packages/MISSING_FILES.md). Current archive names,
completeness and counts are in [the release summary](data-packages/CURRENT_RELEASE.md).
Both data packages are complete: 39 observer-label ages, the registered dynamic
ice cache, all three original folds and shared inputs are included. The
[Albedo recovery command](docs/albedo_recovery.md) remains available for repeatable
retrieval. The dataset DOI is [10.5281/zenodo.25383933](https://doi.org/10.5281/zenodo.25383933).
The all-versions DOI is [10.5281/zenodo.25383932](https://doi.org/10.5281/zenodo.25383932).
Downloads are pinned to published version 25383933 and verified against the
repository's SHA-256 checksums.

```bash
python tools/data_packages.py list
python tools/data_packages.py download --package shared-inputs
python tools/data_packages.py download --package sequential-inputs
python tools/data_packages.py check --workflow snapshot
```

Use `--historical-inputs data/packages/shared-inputs` for the snapshot after
installation. Download, extraction and verification use only Python's standard
library; model training uses the environment described above.

Large data belong in `data/` (ignored by Git) and a separate research data archive.
The 3.4 GB predictor raster and original modern map are in the shared ZIP,
outside Git.
Included files comprise the 26 MB corrected 5 ka votes, example masks, production
reference maps, code and provenance. Every repository file is below 45 MiB.

The [single-age replay guide](examples/sequential_5ka_replay/README.md) describes
which completed-run checkpoints and confidence files are still needed to replay
the saved production 5 ka map. A fresh full chain starts at 1 ka and generates
its own predecessors; it does not need those completed-run checkpoints.

Release metadata still needs an author-selected code license and the manuscript
citation. The published Zenodo dataset is licensed under CC BY 4.0; this does
not assign a license to the code.
