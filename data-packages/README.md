# Downloadable input packages

For the authoritative current status, archive names and missing counts, see
[CURRENT_RELEASE.md](CURRENT_RELEASE.md). When Albedo is restored, the
[recovery command](../docs/albedo_recovery.md) downloads, verifies and packages
the remaining original ice/fold inputs in one operation.

Packages assembled before Albedo recovery: **2026-12-18-v2**. The shared archive remains at v1; the
sequential archive is rebuilt at v2. ZIP files are built locally under
`dist/data-packages/` and are excluded from Git. This directory contains their
trusted catalog, per-file manifests, metadata and exact missing-input inventory.

| Package | Archive size | Status |
|---|---:|---|
| `shared-inputs-2026-12-18-v1.zip` | 3,469,398,731 bytes (3.47 GB) | Complete: five shared inputs. |
| `sequential-inputs-2026-12-18-v2.zip` | 717,985,526 bytes (718 MB) | All 39 observer-label ages included; 42 other inputs still missing. |

The shared package plus the snapshot files in this repository is sufficient to
prepare/train the independent 5 ka example. The pre-recovery v2 sequential package
contains all 39 corrected vote rasters and matching CSVs, the verified original middle fold, and the
exact Natural Earth ZIP/source metadata. It is an author staging package, not a
complete release of the manuscript's sequential inputs.

See [MISSING_FILES.md](MISSING_FILES.md) for every absent label file, fold and
ice-mask age, or [missing-files.json](missing-files.json) for machine-readable
records. The real cached ice filenames cannot be known until its original
manifest is supplied; the 39 required ages are listed individually without
inventing filenames.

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
never overwritten. At least about 7 GB free space is needed to keep both the
shared ZIP and its extracted files, before allocating space for training outputs.
Archives use ZIP64 with stored entries; original GeoTIFF bytes and checksums are
preserved without recompression or resampling.

If the v1 sequential package is already installed, preserve it and install v2 in
a new directory:

```bash
python tools/data_packages.py install --package sequential-inputs --archive dist/data-packages/sequential-inputs-2026-12-18-v2.zip --directory data/packages/sequential-inputs-2026-12-18-v2
python tools/data_packages.py verify --package sequential-inputs --directory data/packages/sequential-inputs-2026-12-18-v2
```

Use that directory's `observer_labels/`, `dynamic_ice/` and `folds/` paths in
workflow arguments. The repository catalog now verifies v2 sequential inputs;
the old v1 archive and installation are retained as historical artifacts.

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

## Download after hosting

**No public URLs have been assigned yet.** The catalog deliberately uses
`download_url: null`. Upload the exact ZIPs to the chosen archive and set their
URLs in `catalog.json`; preserve the recorded sizes and SHA-256 checksums.
Then users can run:

```bash
python tools/data_packages.py download --package shared-inputs
python tools/data_packages.py download --package sequential-inputs
```

Alternatively, pass an explicit archive URL:

```bash
python tools/data_packages.py download --package shared-inputs --url https://YOUR-ARCHIVE/shared-inputs-2026-12-18-v1.zip
```

Download checks the bytes against the repository's catalog before installation.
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

Once the sequential package is complete, the production/validation guides use:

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

Data sources, redistribution terms and a code/data citation still need author
review before public release. The archive build does not publish any files.
