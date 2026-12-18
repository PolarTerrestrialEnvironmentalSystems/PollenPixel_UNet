# Recover the original Albedo ice cache and folds

The recovery command downloads original inputs, verifies them, rebuilds the sequential
archive and installs the new version. It starts no training or Slurm jobs.
Current data availability is in [the release summary](../data-packages/CURRENT_RELEASE.md);
the package remains incomplete until a real recovery succeeds.

## When Albedo is available again

Run from the repository root in a terminal with OpenSSH (`ssh`) and Python 3.11+
available. Local raster verification needs NumPy, Rasterio and Affine from the
project environment; the remote exporter uses only Python's standard library.
The existing shared inputs, corrected observer-label staging/receipts and an
extracted sequential package containing the Natural Earth inputs must remain
available locally.

First inspect the offline plan:

```powershell
python tools/recover_albedo_inputs.py plan
```

Then, with the AWI network/VPN connected and Albedo restored:

```powershell
python tools/recover_albedo_inputs.py run --version albedo-complete-v1
```

The command opens **one SSH connection** to `lschild@albedo1.dmawi.de`. Use the
normal SSH authentication prompt; the script never stores a password or disables
host-key verification. Binary output is saved directly by Python, avoiding
PowerShell text redirection. Python source executes in memory on Albedo with
bytecode writes disabled. No helper, temporary archive or output file is created
on the server.

## Original source selection

The default ice lookup first follows the sealed original production chain:

```text
/albedo/work/projects/p_landcoverUNET/unet/runs/something_old_new_sequential_BD_20261210_190023/control/chain.json
```

The chain must match its own seal **and** the chain hash saved in our existing
production-map export receipt; see [the local source reference](../provenance/albedo_source_reference.json).
Its registered ice-manifest receipt must match the source file, including for
an explicit relocated `--ice-manifest`. If the chain file is unavailable, the
original historical ice-source plan is used as a
locator; every requested age must still exist. Nothing is extrapolated or
regenerated. The offline plan prints the exact default paths.

For folds, the script checks only the three existing locations used by the
original validation preparer, under the project root:

```text
data_tgs/prepared/selection_source/stage_1b_setup
data_tgs/prepared/stage_1a/folds
data_tgs/prepared/pilot_five_ages
```

A candidate must contain all three original fold files and match the archived
middle-fold geometry. The complete three-fold geometry fingerprints are compared
across candidates. Copies that differ only in JSON metadata use the original
preparer's search order above; their source-byte and geometry hashes are recorded
in the transfer receipt. Differences in actual train/validation/test/buffer
assignments still stop recovery and list every candidate directory/fingerprint.
There is no recursive search or replacement-fold generation.

If the files have moved, supply exact paths:

```powershell
python tools/recover_albedo_inputs.py run --version albedo-complete-v1 --ice-manifest /actual/cache/manifest.json --fold-dir /actual/original/folds
```

Other options include `--host`, `--remote-python`, `--production-chain`,
`--ice-source-plan`, `--shared-inputs`, `--sequential-source` and
`--existing-package`. An explicit ice source plan bypasses production-chain
discovery. `--existing-package` should point to an existing extracted package directory if
automatic local detection does not find it.

## What is downloaded and checked

The archive contains **43 files**: 39 manifest-declared ice rasters, the original
manifest, and all three fold JSON files. Fold 01 is re-read to verify that the two
missing folds belong to the same original family; it is not reconstructed from
the archived middle-fold reference.

Before transferring any bytes, the remote exporter checks the ice policy,
source name, source/manifest identity seals, original water-mask hash, all 39
chronological indices, cached file hashes and original fold geometry. Actual
cache filenames come from the original manifest, including nested directories.

Locally, verification checks:

- Every transferred size and SHA-256 digest, against both the remote receipt and
  original ice-manifest entries; source changes during streaming fail the transfer.
- Safe archive membership: only the declared original files, with no duplicate,
  escaping, symlink, hardlink or sparse entries.
- Raster grid/CRS alignment, uint8 single-band schema, nodata 255, binary values
  and no unknown ice status on land, for all 39 ages.
- The archived fold-01 geometry fingerprint, original 256-pixel tiles/buffers,
  common permanent test geography/tile universe, and separate validation areas.

Only after those checks pass are files copied into the existing Git-ignored
staging directory. Existing files must match exactly; conflicting files are
never replaced. The rebuilt archive includes the already transferred corrected
observer labels and existing Natural Earth inputs. The shared ZIP is reused
unchanged.

## Outputs

Raw transfers and verification receipts are retained under:

```text
data/albedo-recovery/TIMESTAMP-ID/
  request.json
  ssh.stderr.log
  inputs.tar
  files/
  verification.json
  completed.json
```

A successful run produces and verifies:

```text
dist/data-packages/sequential-inputs-albedo-complete-v1.zip
data/packages/sequential-inputs-albedo-complete-v1/
```

It refreshes the catalog, per-file manifest, missing-input list and
[current release summary](../data-packages/CURRENT_RELEASE.md), and records
`data-packages/albedo-recovery.json`. The original v1/v2 archives and installed
files are retained. The complete package must have no missing required inputs;
otherwise recovery fails without reporting success.

The verifier/readiness command automatically selects a matching versioned
installation from the current catalog:

```powershell
python tools/data_packages.py verify --package sequential-inputs --require-complete
python tools/data_packages.py check --workflow validation
```

Use the newly installed directory's `observer_labels/`, `dynamic_ice/manifest.json`
and `folds/` paths in the main workflow commands. Shared inputs stay at
`data/packages/shared-inputs/`. A full GPU reconstruction is a separate action.

## Separate stages and failures

The stages can also be run separately:

```powershell
python tools/recover_albedo_inputs.py fetch
python tools/recover_albedo_inputs.py verify --transfer data/albedo-recovery/TIMESTAMP-ID
python tools/recover_albedo_inputs.py rebuild --transfer data/albedo-recovery/TIMESTAMP-ID --version albedo-complete-v1
```

`fetch` alone downloads without changing the catalog. `verify` performs all
checks locally. `rebuild` re-verifies the downloaded inputs and does not reconnect
to Albedo. Failed/interrupted transfers retain `.partial` files for inspection;
there are no automatic retries or silent resumptions. A local exclusive lock
prevents concurrent combined recoveries. A new archive/install version is required
if the selected version already exists. If archive creation succeeded but final
installation was interrupted, use the standard local package installer with a
new extraction directory rather than downloading again.

If the transfer succeeded but local raster verification failed, reuse its
`inputs.tar` with `rebuild --transfer ...`; do not run `run` again just to repeat
the download. Local verification selects Rasterio's bundled PROJ/GDAL data when
available, preventing a system PostGIS installation's incompatible `proj.db`
from taking precedence. This selection affects only the running Python process
and does not edit Windows or PostgreSQL settings.

SSH prompts, progress and remote tracebacks remain visible and are also saved
in `ssh.stderr.log`. An unsuccessful SSH/export command writes `failure.json`
with its exit status and leaves the partial archive untouched. The terminal
reports the log path instead of printing the long encoded SSH command. If fold
geometries genuinely differ, that log identifies the candidate paths and hashes
needed to select the original set with `--fold-dir`.

The offline tests use tiny synthetic inputs and replace SSH with a local Python
exporter. They exercise the real verification, archive builder and installer;
they do not establish that the real server paths are still available.
