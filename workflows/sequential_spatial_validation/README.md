# Main workflow: sequential D spatial-validation folds

Run **three independent D chains**, `D_fold_1`, `D_fold_2`, `D_fold_3`, each
covering 1,000–20,000 BP in 500-year increments: **117 fits** in total. Each fold
starts with fresh weights and the modern map at 1 ka, then uses strictly its own
preceding final weights, Gaussian128 prediction and confidence. Production-chain
outputs and other folds never supply initialization or feedback.

The original implementation and detailed scientific design are preserved in
[`engine/`](engine/README.md). Each fold uses its original geographic partition,
buffers, training-only predictor normalization and training-only class statistics.
Use the original fold files; generating new folds would be a different assessment.
Historical development exposure limits interpretation as untouched spatial tests.

## Inputs

Supply the production workflow's 39 corrected-label ages, original shared rasters
and verified dynamic-ice cache, plus the original `fold_00.json`, `fold_01.json`,
`fold_02.json`. The archived middle-fold fingerprint and shared test geography are
checked. Only the middle-fold reference is currently bundled; the complete original
three-fold set remains an external required input.

## Prepare and check

Install the [data packages](../../data-packages/README.md) and run
`python tools/data_packages.py check --workflow validation` first. If inputs are
missing, use the [Albedo recovery guide](../../docs/albedo_recovery.md); all cached
ice and original folds must be supplied before running this workflow.
The readiness output prints the selected installation directories. For a
versioned installation, substitute that directory for `data/packages/sequential-inputs`
in the arguments below; the current local complete installation is
`data/packages/sequential-inputs-albedo-complete-v1/`.

From the repository root in the appropriate cluster environment:

```bash
python workflows/sequential_spatial_validation/engine/sequential.py prepare \
  --suite /path/to/new-validation-suite \
  --label-root data/packages/sequential-inputs/observer_labels \
  --historical-inputs data/packages/shared-inputs \
  --ice-manifest data/packages/sequential-inputs/dynamic_ice/manifest.json \
  --fold-dir data/packages/sequential-inputs/folds
python /path/to/new-validation-suite/control/sequential.py preflight --suite /path/to/new-validation-suite
```

## Preview and submit

```bash
python /path/to/new-validation-suite/control/submit.py --suite /path/to/new-validation-suite
python /path/to/new-validation-suite/control/submit.py --suite /path/to/new-validation-suite --submit
```

Preview precedes explicit submission. Original duplicate guards and `afterok`
dependencies apply separately to each fold. Review archived cluster/account and
environment paths for the target system. Preparation does not start training.

## Outputs and evaluation

Outputs are separated by fold and age:

```text
SUITE/chains/D_fold_1/AGE/
SUITE/chains/D_fold_2/AGE/
SUITE/chains/D_fold_3/AGE/
```

Each runtime includes its plan, final checkpoint, four inference variants,
`evaluation.json` and completion receipts. Only Gaussian128 is evaluated and
fed forward. Summarize the saved evaluation records with:

```bash
python /path/to/new-validation-suite/control/sequential.py summarize --suite /path/to/new-validation-suite
```

Keep unadjusted evaluation products. Label-assisted ice/water presentation exports
do not replace held-out scores. The complete validation chains have not been
rerun locally as part of repository assembly.
