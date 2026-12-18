# Something old, something new: seven fits at 10 ka

**Prepared code only. Nothing is submitted by extracting, preparing, or preflighting.**
Corrected observer labels are not available yet. No real-data preflight or scientific
training has been performed for this experiment. Separate validation runs are outside
this suite; its seeded legacy 90/10 tile split provides exploratory scores only.

## Reserved corrected-label directory — Albedo only

`/albedo/work/projects/p_landcoverUNET/unet/data/observer_labels_corrected_20261210`

The user will transfer labels directly from another server. There is no local label
directory requirement. Label raster and class CSV filenames are supplied explicitly
after that transfer. Preparation refuses to fall back to any old labels. It reads
these files without moving, rewriting or resampling them. Prepare only after the
transfer is complete; subsequent changes invalidate the run's input hashes.

The raster schema is one raw nonnegative vote band per class, followed by one
observation-mask band. The CSV requires `band_index,class_code`, consecutive 1-based
indices, and the observation-mask row last. Observation polarity must be stated
explicitly as `positive` (observed > 0) or `zero` (observed == 0). All source class
codes are preserved in order, except 220, which is externally prescribed ice.
Classes 50 and 210 are not silently removed. The output vocabulary is finalized
only after reading the corrected CSV. Unknown distance-matrix classes fail preparation.

## The seven configurations

| Index | ID | Hyperparameters | Both map inputs | Target smoothing | Differentiable temporal CE |
|---|---|---|---|---|---|
| 0 | A_legacy_scalar | Legacy | Scalar | Off | Off |
| 1 | B_legacy_onehot | Legacy | One-hot | Off | Off |
| 2 | C_swept_scalar | Swept | Scalar | Off | Off |
| 3 | D_swept_onehot | Swept | One-hot | Off | Off |
| 4 | E_swept_onehot_smoothing | Swept | One-hot | On | Off |
| 5 | F_swept_onehot_temporal | Swept | One-hot | Off | On |
| 6 | G_swept_onehot_both | Swept | One-hot | On | On |

All start from fresh weights. No predecessor checkpoint is required or loaded.
All use the SAME original 9.5 ka prediction and raw confidence, unchanged. Both map
encodings always switch together. The one-hot vocabulary includes every observed
modern/previous input class plus output classes; input-only ice remains a category,
whereas the current-age mask prescribes output ice. Category vectors are blended
before scaling. Scalar inputs retain the original arithmetic on raw class codes.

HNM, inference rare boost (fixed 1.0), rare specialist, rare oversampling,
rare-centered windows, distance loss, F1 confidence and ensemble are OFF throughout.
Rare classes remain dynamic, using legacy frequency < .03, but no rare feature is enabled.

## Which swept changes are transferred

Values are taken from the saved final sweep selection, included under `reference/`.
This is a transfer of those settings to the unnumbered legacy trainer, not a new sweep.

| Parameter | Legacy A/B | Swept C–G |
|---|---:|---:|
| AdamW learning rate | .003 | .0018884888996818765 |
| AdamW weight decay | .0001 | .000024045918836208763 |
| Focal exponent | 3 | 4.466366771693331 |
| Modern input scale | .35 | 1.9062608521565076 |
| Previous input scale | .35 | 1.8745283725702642 |
| Confidence gate | .50 | .40 |

Only E/G redistribute raw votes using the existing ecological distance matrix and
temperature .12918653733528832, before adding the .05 pseudocount. Other arms use
exact legacy `(votes+.05)/sum(votes+.05)`. Dirichlet alpha stays `clip(1+.4*raw_votes,.8,6)`.
Class frequencies and weights always use UNSMOOTHED legacy targets so smoothing
does not silently alter class weighting or the rare list.

Only F/G replace the main-loop temporal block with the existing confidence-weighted
differentiable CE, coefficient .0944138326016231, threshold .60, and raw previous
class codes. Observer evidence for a changed dominant class suppresses this penalty.
A–E retain the legacy nondifferentiable term, coefficient .18, including its
comparison of argmax indices to blended scalar codes. It adds no gradient.

All retain unnumbered loss coefficients `[1,.3,.5,.3,.1]`, teacher-forcing endpoints
.35/.08, modern decline start 14000 BP (influence 1 at 10 ka), batch 8, gradient
clipping 1, base-64 historical U-Net, constant LR, final-step checkpoint selection,
and the original sparse-label budget reduction. Requested budget is 1500 updates;
actual effective steps may reduce to 675, identically determined in every arm.
Batch size 2, forcing 0/0, changed modern decay, fixed rare IDs and other non-swept
settings in the newer final config are deliberately not imported.

## Shared dynamic ice and experimental controls

The verified existing ICEM manifest resolves the actual 10 ka mask file, including
nested names; no cache filename is guessed. Its policy uses ICEM > 0 BEFORE
nearest-neighbour alignment, exact 100-year chronology (10 ka = source layer 161),
and the same original water mask. No masks are regenerated. The manifest identity,
mask hash, chronology, grid, schema and water-mask hash are verified.

Prescribed current-age ice is excluded from all supervision. Ice is also excluded
from legacy Dice, which otherwise remains full-tile; technical padding is excluded.
The network does not learn output 220. In ALL 28 maps, ice on land is set to 220,
vegetation confidence on ice is NoData (-1), and water has precedence (255/-1).
This is a legacy-method reference WITH corrected labels and prescribed ice, not
an unchanged historical reproduction. Old maps and labels are never overwritten.

The seed defaults to 20261210, one seed initially. The same eligible windows and
90/10 split indices are frozen for all arms. Eligibility requires >=5% land and
>=10 observed ice-free pixels with non-ice votes, preventing empty-epoch hangs.
Original last-edge window clamping is retained, so some edge windows can overlap;
these scores are NOT independent validation. Statistics cover all eligible windows,
as in legacy; augmentation is disabled during statistics so all arms consume the
same RNG sequence before initialization. Historical normalization is reused.
Scalar and one-hot networks have different input dimensions; they share a seed,
but cannot have identical first-layer tensors. Initial-weight hashes are recorded.

## Four inference versions per saved final checkpoint

| Directory | Stitching | Overlap |
|---|---|---:|
| legacy_overlap64 | Original confidence × edge taper tile winner | 64 px |
| legacy_overlap128 | Original confidence × edge taper tile winner | 128 px |
| gaussian_overlap64 | Gaussian weighted probability average | 64 px |
| gaussian_overlap128 | Gaussian weighted probability average | 128 px |

All use 256 px tiles; Gaussian sigma is FIXED at 64 px for both widths.
Gaussian weights are applied to class probabilities before argmax, with no
postprocessing of the final class map. Legacy confidence is the winning tile's
unboosted maximum probability; Gaussian confidence is the averaged maximum
probability. Confidence therefore has method-specific meaning.

No training-end inference is duplicated: the original training routine's inference
callback is deferred, then all four variants load the same final checkpoint strictly.
The original unsafe inference-only CLI is never used.

## LOCAL WINDOWS POWERSHELL — optional upload later

```powershell
scp "C:/Users/lschild/Documents/ChatGPT/HPC set up/something-old-new-10ka-bundle.tar.gz" lschild@albedo0.dmawi.de:~/
```

## ALBEDO BASH — prepare after corrected labels are transferred

```bash
PROJECT=/albedo/work/projects/p_landcoverUNET/unet
LABELS="$PROJECT/data/observer_labels_corrected_20261210"
CODE=$(mktemp -d "$PROJECT/runs/oldnew10ka_code_XXXXXX")
tar -xzf "$HOME/something-old-new-10ka-bundle.tar.gz" -C "$CODE"
SUITE="$PROJECT/runs/something_old_new_10ka_$(date +%Y%m%d_%H%M%S)"
```

Replace the TWO filenames below with the actual transferred files. Do not copy a
previous label file into their place. Confirm the observation polarity from the
corrected generator; `positive` below is an example, not an inferred policy.

```bash
bash "$CODE/prepare.sh" --suite "$SUITE" \
  --labels "$LABELS/ACTUAL_10KA_VOTES.tif" \
  --mapping "$LABELS/ACTUAL_10KA_CLASSES.csv" \
  --observation-polarity positive
```

By default, preparation reads the prepared ice cache location from
`runs/historical_selected_icefix_20261209_103534/control/plan.json`. It reads inputs
only. If the cache moved, supply `--ice-manifest /actual/cache/manifest.json` to
`prepare.sh`. Do not guess individual mask names. Original environmental, modern,
9.5 ka prediction/confidence, stats and distance inputs default to the verified
`pure_legacy_10000_20261209_161441_Ee0Wu2/control/inputs`; hashes must match the
historical receipts, excluding historical labels and the unused checkpoint.

Run the CPU preflight in the selected Python environment, without submitting jobs:

```bash
module load python/3.11.7
source "$PROJECT/.venv/bin/activate"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python -B "$SUITE/control/experiment.py" preflight --suite "$SUITE"
bash "$SUITE/control/submit.sh"
```

The last command PREVIEWS submission only. Preparation and preflight must pass
against the corrected data before any submission is allowed. Preflight exercises
all seven real-source base-64 U-Net CPU forward/backward paths with no optimizer
updates. Real CUDA/runtime behavior is checked only when the user later runs jobs.

## ALBEDO BASH — future explicit submission, only when requested

```bash
bash "$SUITE/control/submit.sh" --submit
```

Default: array 0–3 with max 4 A100s, then array 4–6 with an `afterok` dependency
on the first array. Thus extras wait until the first four training AND inference
tasks succeed. Failure leaves extras pending; nothing is cancelled automatically.
Each task requests one A100, 8 CPUs, 64 GB, 12h, account
`ptu_biodiver.ptu_biodiver`, gpu partition, QoS 12h. No runtime guarantee is made.

If the user later confirms higher allowance, `--max-parallel 7 --submit` uses one
0–6 array and permits all seven simultaneously. Merely specifying max parallel
without `--submit` still only previews. Submission and worker locks prevent
duplicates. A partial failure requires inspection and a fresh isolated suite;
the scripts do not silently retry or overwrite results.

## Status, outputs and provenance

```bash
python -B "$SUITE/control/experiment.py" status --suite "$SUITE"
```

`results/MODEL_ID/training/unet_LCov10000_chain_final.pt` is the final checkpoint.
`results/MODEL_ID/inference/METHOD_overlapWIDTH/` contains predicted and confidence
GeoTIFFs plus a completion receipt. `completed.json` binds all four variants to
the SAME checkpoint SHA256. The suite freezes source, plan, exact input hashes,
raw/output/input vocabularies, split indices and windows. Adapter source, AST
change counts, actual optimizer steps/LR/weight decay, initial weights, environment
preflight and full settings are recorded. Original source is byte-for-byte unchanged.

All future downloads belong under local `predictions/something_old_new_10ka/`.
No automatic download or submission is part of this package. Separate ecological
validation is subsequent work; do not describe the historical trainer's final
training-batch scores as held-out accuracy.

## Optional structural comparison after all 28 maps are complete

```bash
python -B "$SUITE/control/compare_structure.py" --suite "$SUITE" \
  --output "$SUITE/structure_comparison" --patches
```

This compares every map to A with legacy overlap 64 on identical common-valid,
ice-free land, without resampling. It reports class fractions, neighbouring-class
transition density, local composition entropy at 32/128/512 pixel windows,
per-class IoU and exact agreement. `--patches` adds 4-neighbour patch counts and
mean/median/largest patch sizes in pixels, and requires SciPy. Omit that flag if
SciPy is unavailable. The comparison may take substantial CPU time; it does not
run automatically in a GPU worker. Its output directory must be new.

Optionally add `--historical-reference /actual/path/UNET_10000.tif` to score the
published historical map separately too. That file's hash is recorded; no map is
silently substituted or downloaded. Prescribed ice agreement is excluded. No
single structure score or acceptance threshold is imposed before reviewing maps.
