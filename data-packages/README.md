# Downloadable input packages

Dataset DOI: [10.5281/zenodo.25383933](https://doi.org/10.5281/zenodo.25383933).
Both packages are published. Downloads use this fixed version; the
[all-versions DOI](https://doi.org/10.5281/zenodo.25383932) groups dataset releases.
Package checksums are unchanged. The dataset license is CC BY 4.0.

Both required data packages are now complete. The original ice cache and all
three fold files were downloaded and verified, and the complete archive was
installed locally. For current archive names and checksums, see
[CURRENT_RELEASE.md](CURRENT_RELEASE.md) and [catalog.json](catalog.json).
The [completed verification report](../provenance/albedo_recovery_completed.json)
and [original server-file receipts](albedo-transfer.json) record the recovered inputs.
The [recovery command](../docs/albedo_recovery.md) remains available for repeatable retrieval.

Current release: **albedo-complete-v1**. The shared archive remains unchanged
from 2026-12-18-v1. ZIP files are built locally under
`dist/data-packages/` and are excluded from Git. This directory contains their
trusted catalog, per-file manifests, metadata and exact missing-input inventory.

| Package | Archive size | Status |
|---|---:|---|
| `shared-inputs-2026-12-18-v1.zip` | 3,469,398,731 bytes (3.47 GB) | Complete: five shared inputs. |
| `sequential-inputs-albedo-complete-v1.zip` | 730,495,206 bytes (730 MB) | Complete: 123 input files, all 39 ages and all three folds. |

The shared package plus the snapshot files in this repository is sufficient to
prepare/train the independent 5 ka example. The complete sequential package adds
all 39 corrected vote/CSV pairs, their registered dynamic-ice cache, all three
original folds, and the exact Natural Earth export source. Pre-recovery v1/v2
archives are retained locally as historical staging versions.

There are no missing required inputs. [MISSING_FILES.md](MISSING_FILES.md) and
[missing-files.json](missing-files.json) record that status. The per-file manifest
preserves the original ice-cache filenames, including nested age directories.

## Install from the local archives

From the repository root, using Python 3.11+ (no third-party dependencies needed
for download, installation or verification):

```bash
python tools/data_packages.py list
python tools/data_packages.py install --package shared-inputs
python tools/data_packages.py install --package sequential-inputs
python tools/data_packages.py check --workflow snapshot
```

The default extraction directories are `data/packages/shared-inputs/` and
`data/packages/sequential-inputs/`, ignored by Git. Existing destinations are
never overwritten. Allow about 8.5 GB to keep both current ZIPs and extracted
datasets, before allocating space for training outputs or older versions.
Archives use ZIP64 with stored entries; original GeoTIFF bytes and checksums are
preserved without recompression or resampling.

If an older sequential package is already installed, preserve it and install
the current complete package in a new directory:

```bash
python tools/data_packages.py install --package sequential-inputs --directory data/packages/sequential-inputs-albedo-complete-v1
python tools/data_packages.py verify --package sequential-inputs --directory data/packages/sequential-inputs-albedo-complete-v1
```

Use that directory's `observer_labels/`, `dynamic_ice/` and `folds/` paths in
workflow arguments. The repository catalog now verifies the complete sequential release;
older archives and installations can be retained as historical artifacts.

To recheck installed bytes:

```bash
python tools/data_packages.py verify --package shared-inputs --require-complete
python tools/data_packages.py verify --package sequential-inputs
python tools/data_packages.py check --workflow validation
```

For the pre-recovery v2 archive, verification confirms all included files but
reports `complete: false`. A successful Albedo recovery builds a later complete
release. Requiring completeness or checking production/validation
readiness exits with status 2 while required files remain absent. Verification
never turns a partial package into a complete dataset.

## Download from Zenodo

The catalog contains verified public links pinned to Zenodo record 25383933.
From the repository root, download and install both packages:

```bash
python tools/data_packages.py download --package shared-inputs
python tools/data_packages.py download --package sequential-inputs
python tools/data_packages.py check --workflow validation
```

For the standalone snapshot, only `shared-inputs` is needed. The
[publication verification report](../provenance/zenodo_download_verification.json)
records matching published sizes and MD5 checksums against the complete local
archives and successful anonymous ZIP-header requests. The public ZIPs were not
downloaded in full again; the downloader checks full SHA-256 on every download.

Download checks the bytes against the repository's catalog and installs the
package automatically.
The installer checks archive membership, rejects unsafe paths/symlinks, and hashes
every extracted file. Interrupted or mismatching downloads retain a `.partial`
file; there is no silent resume or overwrite. A local `--archive` installation
works without network access. No sign-in, Albedo mount or original source-share
access is required for installed package inputs.

## Use the installed data

Snapshot:

```bash
python examples/snapshot_5ka/run.py prepare --historical-inputs data/packages/shared-inputs --suite runs/5ka-from-package
python examples/snapshot_5ka/run.py preflight --suite runs/5ka-from-package
python examples/snapshot_5ka/run.py run --suite runs/5ka-from-package --device cuda
```

The production/validation guides use:

```text
--historical-inputs data/packages/shared-inputs
--label-root data/packages/sequential-inputs/observer_labels
--ice-manifest data/packages/sequential-inputs/dynamic_ice/manifest.json
--fold-dir data/packages/sequential-inputs/folds     # validation only
```

The full scientific engines and original cluster launchers are unchanged. GPU
resources and the Python/CUDA environment are separate requirements. A matching
original software lock is still a release task; no such lock has been fabricated.

## Rebuild with additional local sources

The 39 corrected label pairs were copied read-only from the user-provided shared
folder into Git-ignored staging at `data/sequential-source/observer_labels/`.
[Transfer receipts](observer-labels-transfer.json) record all 78 SHA-256 hashes;
[validation](observer-labels-validation.json) confirms their grids and band
schemas. The 5 ka files match the original frozen snapshot inputs.

```bash
python tools/build_data_packages.py \
  --shared-inputs /path/to/original-shared-inputs \
  --sequential-source /path/to/additional-sequential-inputs \
  --natural-earth-zip /path/to/ne_50m_land.zip \
  --natural-earth-source /path/to/ne_50m_land.source.json \
  --version NEW-RELEASE
```

Add `--sequential-only` to reuse the existing catalogued shared package unchanged.
When staging includes `observer_labels-transfer.json`, its frozen source-copy
receipts are used to verify every observer-label file during archive assembly.

The optional sequential source has `observer_labels/`, `dynamic_ice/` and `folds/`
directories matching the paths above. Original ice filenames/layout remain as
declared by its manifest. The builder checks the historical shared-input hashes,
the middle-fold geometry, and any supplied ice-manifest identity, chronology and
water-mask identity. It does not derive replacement folds, substitute old labels,
or generate a new ice cache. New archive destinations must not already exist.
The catalog/manifests are refreshed for that release and should be committed
together with its code. The optional [raster metadata](raster_metadata.json) and
[data dictionary](DATA_DICTIONARY.md) describe this original shared dataset.

The published dataset supplies its own license and citation metadata. Code
licensing and the manuscript citation remain separate author decisions.
The archive build does not publish any files.
