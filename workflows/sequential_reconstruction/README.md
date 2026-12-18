# Main workflow: sequential D reconstruction

Produce one D reconstruction chain from 1,000 through 20,000 BP in 500-year
increments: **39 fits**. The first age uses fresh weights and the modern-map
anchor. Later ages strictly load their own preceding final-step weights and
Gaussian probability-average map/confidence (overlap 128, sigma 64). Every age
starts a fresh AdamW optimizer. Only Gaussian128 feeds forward; four inference
variants are retained per checkpoint.

`engine/` is the byte-preserved original B/D production package. Its historical
README describes both chains. **For this manuscript workflow, use the D-only
submission command below**, which retains the original preparation/verification
but schedules no B fits. Preparation and preflight still inventory the archived
B/D templates; those are not trained models.

## Inputs

- Corrected `LCov_AGE/vote_counts_new.tif` and `band_classes_new.csv` for all 39 ages.
- Original shared predictor/modern/water rasters, historical normalization and
  distance CSV, matching the engine's historical source manifest.
- Verified dynamic-ice cache and manifest for all ages. Effective training ice is
  dynamic ice UNION original modern ALA ice.

Input identities, class sets/order, grids and predecessor receipts are checked.
Missing or incompatible sources stop the workflow. See
[the archived scientific design](engine/README.md) and [methods](../../docs/methods.md).

## Prepare and check

Install the [data packages](../../data-packages/README.md) and run
`python tools/data_packages.py check --workflow production` first. If inputs are
missing, use the [Albedo recovery guide](../../docs/albedo_recovery.md) and resolve
the missing-file list before preparing all ages.
The readiness output prints the selected installation directories. For a
versioned installation, substitute that directory for `data/packages/sequential-inputs`
in the arguments below; the current local complete installation is
`data/packages/sequential-inputs-albedo-complete-v1/`.

Run from the repository root in the appropriate cluster environment. Use a new
suite directory outside the source inputs:

```bash
python workflows/sequential_reconstruction/engine/sequential.py prepare \
  --suite /path/to/new-production-suite \
  --label-root data/packages/sequential-inputs/observer_labels \
  --historical-inputs data/packages/shared-inputs \
  --ice-manifest data/packages/sequential-inputs/dynamic_ice/manifest.json
python /path/to/new-production-suite/control/sequential.py preflight --suite /path/to/new-production-suite
```

The preflight checks actual base-64 U-Nets without optimizer updates.

## Preview and submit D only

```bash
python workflows/sequential_reconstruction/submit_d.py --suite /path/to/new-production-suite
python workflows/sequential_reconstruction/submit_d.py --suite /path/to/new-production-suite --submit
```

The first command only previews **39 D jobs**. The second explicitly submits them
with `afterok` dependencies. Original duplicate-submission guards, source checks,
worker scripts and own-chain predecessor checks remain active. No B jobs are
submitted. A failed age blocks downstream ages. Review the archived worker's
account, environment and resources before using it on a different cluster.

This is the original D branch of the B/D experiment, not a new loss, initialization
or validation design. Production's random tile partition/global normalization
differs from [spatial validation](../sequential_spatial_validation/README.md).

## Outputs

For each age:

```text
SUITE/chains/D_swept_onehot/AGE/
  control/plan.json
  results/D_swept_onehot/training/
  results/D_swept_onehot/inference/gaussian_overlap128/
  chain-completed.json
```

Keep raw feedback maps/confidence and receipts. Apply the separate
[map postprocessing](../map_postprocessing/README.md) only to final export copies.
The complete sequence has not been rerun locally as part of repository assembly.
