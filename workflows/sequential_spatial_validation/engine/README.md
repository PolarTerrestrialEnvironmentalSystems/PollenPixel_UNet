# D-only spatial validation: three original folds

New isolated code package. No existing B/D reconstruction, source, completed map,
dynamic ice cache, corrected label raster or job is modified. No job has been
submitted by preparing this package.

## Approved experiment

Three independent chains, `D_fold_1`, `D_fold_2`, `D_fold_3`, each covering
1,000–20,000 BP in 500-year increments: 39 ages, 117 fits total. All use version
`D_swept_onehot`. There is no B model, new sweep or additional full-model fit.

Each starts from the original modern ALA map and fresh weights at 1,000 BP.
Subsequent ages strictly load the same fold's preceding final-step weights, with
fresh AdamW state. Own-fold Gaussian probability averaging, overlap 128, tile
256, sigma 64 map and matching confidence feed forward. No checkpoint, map,
confidence or optimizer state is imported from the running B/D reconstruction or
another fold. Missing/changed/incompatible predecessors stop the chain without a
fresh-start fallback. First-age confidence is the current D anchor rule: 1 on
valid ice-free modern land, -1 elsewhere.

Four inference variants per checkpoint are retained to match the current D run:
legacy winner and Gaussian probability averaging, each overlap 64/128. Only
Gaussian128 feeds forward and is evaluated. There are 468 inference outputs from
117 trained models. Diagnostic variants do not select checkpoints or parameters.

## Original spatial geometry

Reuses `fold_00.json`, `fold_01.json`, `fold_02.json` from an existing Albedo
directory. Auto-discovery checks, in order:

1. `PROJECT/data_tgs/prepared/selection_source/stage_1b_setup`
2. `PROJECT/data_tgs/prepared/stage_1a/folds`
3. `PROJECT/data_tgs/prepared/pilot_five_ages`

An explicit `--fold-dir` can name the original directory. The middle fold's
window/partition fingerprint must match archived sweep fold 2:
`e7f083792207ddb85749689071402c8a42337ebb4695def5b3fee1440efe85e5`.
All three must use the same tile universe, common permanent test geography,
distinct validation tiles, 256-pixel tiles and the original 256-pixel buffers.
Grid registration and train/validation/test separation are checked. Layouts are
copied and hashed. Missing or incompatible original layouts stop preparation.
No fold search, replacement, fraction balancing or rare-class coverage gate is
performed. Fixed geography is reused at every age, including where observation
support varies. Labels are the corrected December 10 source directory.

The old fold files' 12-class lists and old label histograms are not adopted as D's
class policy or statistics. All corrected-label nonice output codes, including
50 and 210, remain; class bands are aligned by code. Input schema remains fixed
across ages and includes modern input-only categories and prescribed ice 220.
A different output code set at any age requires an explicit policy decision.

## What changes relative to exploratory D

Only the approved spatial evaluation/statistics policy replaces the exploratory
random 90/10 split and historical global normalization:

- Training uses eligible original D tiles assigned to this fold's TRAIN area.
  Validation, permanent test, exclusion buffers and unassigned regions are never
  used for optimizer updates or class-frequency statistics.
- Each fold computes its own environmental normalization from finite land pixels
  in its saved TRAIN windows, excluding nodata and the original technical
  sentinel. This uses no label-derived selection. The same historical predictor
  raster is used at every age, so these training-only means/stds are reused
  within a fold. The actual NPZ, window identity and statistics are frozen.
- At each age, D's original observation-weighted unsmoothed soft-target class
  statistics, weights, rare-class definition and sparse weighted-mass budget are
  computed ONLY from that fold's eligible TRAIN windows. Augmentation is disabled
  for statistics. Scope, mass, frequencies and rare IDs are recorded.

All model/loss settings otherwise match the running D reconstruction: LR
.0018884888996818765, weight decay .000024045918836208763, gamma
4.466366771693331, modern/previous scales 1.9062608521565076 and
1.8745283725702642, confidence gate .40. Seed 20261210, base-64 historical U-Net,
batch 8, clip 1, teacher forcing .35/.08. Both maps one-hot; blend category vectors
before scaling. No ecological target smoothing, differentiable temporal loss,
HNM, rare inference boost, specialist, oversampling, rare-centered windows, F1
confidence, distance loss or ensemble. Composite coefficients `[1,.3,.5,.3,.1]`;
original nondifferentiable temporal .18/threshold .60 and scalar-code quirk remain.
Raw targets `(votes+.05)/sum(votes+.05)`, alpha `clip(1+.4*votes,.8,6)`.

Requested budget 1500 updates; original weighted-mass <30,000,000 reduction to
675 remains, now based on TRAIN scope. Actual budget/updates are recorded. Final
step checkpoint, no early stopping or held-out checkpoint selection. Modern
influence is 1 through 14 ka, original linear decay thereafter, synchronized
through training/inference/gating/metadata. LR age gamma 1. Whole-training-tile
legacy Dice excludes prescribed ice and technical padding; those tiles have
already been separated from held-out areas by the original buffers.

## Ice and data identity

`ICE(age) = dynamic(age)==1 OR ORIGINAL ALA_reclass.tif==220`. A new union per age
is shared read-only by the three fold plans. Ice overrides WATER everywhere:
220/-1 on all ice, 255/-1 on remaining water. No learned ice output. Ice excluded
from supervision, class statistics, Dice and evaluation. Corrected raw labels
remain on the servers and are never downloaded by this package.

The verified ICEM manifest resolves actual nested per-age filenames, hashes,
chronology `(26100-age)/100`, grid and water-mask identity. All 39 ages must be
present. Missing cached masks stop preparation; this package never generates or
regenerates masks. Historical environmental predictor identities remain pinned.

Original unnumbered trainer SHA256:
`5632d6cb611bc8d7c6b59684a659bc64d1e4b41c527d7ac7f853246f00b5e96a`.
It is kept unchanged; guarded adapters and their generated source are recorded.

## Spatial evaluation

Every completed fold-age gets `evaluation.json` with train, validation and
permanent-test scores from the Gaussian128 final map, restricted to that fold's
saved partition. Reference is unsmoothed NONICE raw-vote argmax; tied majorities
resolve by frozen class order, and tie counts are reported. This preserves the
original spatial-score convention. No 50/140/210 ecological exclusions are
introduced. Evaluation support is positive observed-mask, ice-free land and
positive nonice vote sum. Scores include accuracy, union-class macro F1,
truth-present balanced accuracy, kappa, training-defined rare F1, per-class
precision/recall/F1 and confusion matrix. Supplemental raw observer agreement is
the equal-pixel mean raw votes for predicted class / ALL raw votes, without
pseudocounts or smoothing.

Empty evaluation support gives JSON null / CSV NA with a note, and does not stop
an otherwise valid trained chain. Usable training supervision, finite gradients,
registered inputs and valid prediction codes remain technical requirements.
Evaluation is not used to select checkpoints, budgets, models or fold layouts.

Some original held-out geography was exposed in earlier exploratory development;
new spatially restricted fits do not make those locations pristine untouched test
data. Report these as spatial evaluations after configuration selection.

## Resource plan

117 GPU jobs: one A100, 8 CPUs, 64 GB, maximum 12 h per job. Three separate
`afterok` chains permit at most 3 concurrently allocated GPUs for this package,
in addition to any existing jobs. Allocation ceiling 1404 GPU-hours. A failed age
stops its downstream dependency chain. No retries, cancellation, resume or
automatic submission from CPU preparation. Duplicate guards persist on failure.

## LOCAL WINDOWS POWERSHELL — upload source only

```powershell
scp "C:/Users/lschild/Documents/ChatGPT/HPC set up/something-old-new-spatial-D-bundle.tar.gz" lschild@albedo0.dmawi.de:~/
```

## ALBEDO BASH — prepare, no submission

```bash
PROJECT=/albedo/work/projects/p_landcoverUNET/unet
CODEVAL=$(mktemp -d "$PROJECT/runs/oldnew_spatial_D_code_XXXXXX")
tar -xzf "$HOME/something-old-new-spatial-D-bundle.tar.gz" -C "$CODEVAL"
SUITEVAL="$PROJECT/runs/something_old_new_spatial_D_$(date +%Y%m%d_%H%M%S)"
bash "$CODEVAL/prepare.sh" --suite "$SUITEVAL"
printf 'Keep this suite path: %s\n' "$SUITEVAL"
```

If the original fold directory is elsewhere, append
`--fold-dir /actual/original/fold/directory`. If ice cache discovery is unavailable,
append `--ice-manifest /actual/verified/ice_masks/manifest.json`.

## ALBEDO BASH — required real-input CPU preflight

```bash
module load python/3.11.7
source "$PROJECT/.venv/bin/activate"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python -B "$SUITEVAL/control/sequential.py" preflight --suite "$SUITEVAL"
```

117 actual base-64 U-Net CPU forward/backward checks, no optimizer updates.
Each future worker also checks its actual own-fold feedback before fitting.

## ALBEDO BASH — status, metrics and submission preview

```bash
python -S "$SUITEVAL/control/status.py" --suite "$SUITEVAL"
python -B "$SUITEVAL/control/sequential.py" summarize --suite "$SUITEVAL"
bash "$SUITEVAL/control/submit.sh"
```

Summary is an explicit read/aggregate operation over completed fold-age receipts;
it creates `spatial_metrics.csv` and `spatial_per_class_metrics.csv` after any
results exist. Individual worker JSONs cannot overwrite another fold's metrics.
The final command only previews 117 dependent jobs after verification. An
explicit future `--submit` would be needed to invoke Slurm; submission is not
authorized by code preparation. All future downloads go under local
workspace `predictions/`.

Local validation uses synthetic inputs and tiny-network fits, plus actual base-64
CPU forward/backward checks. These are software fixtures, not ecological results.
Actual Albedo fold discovery, data preparation and real-input preflight remain
pending at delivery.
