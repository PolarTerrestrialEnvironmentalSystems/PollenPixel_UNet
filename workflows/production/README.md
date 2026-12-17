# Sequential B and D, 1,000–20,000 BP

Preparation package only. The scientific design is 39 ages per independent chain,
500-year increments, 78 fits total. No jobs have been submitted by building this
package. The original 10 ka and 14 ka snapshot packages and existing runs remain
unchanged.

## Accepted chain design

- First age: use the original `ALA_reclass.tif` modern map as previous-map input;
  start with fresh weights, seed 20261210. Derived anchor confidence is 1 on valid
  ice-free land and -1 elsewhere. This is a declared input constant, not a learned
  confidence. The modern map itself is never rewritten.
- Later ages: load strictly the SAME chain's preceding final-step checkpoint.
  Use that chain's Gaussian probability average, overlap 128, sigma 64 map and its
  matching maximum-averaged-probability confidence as feedback. No legacy map,
  historical snapshot, other chain, or diagnostic map can substitute.
- Create fresh AdamW at every age, as in the original trainer's warm-start mode.
  Do not transfer optimizer state. No silent fallback to fresh weights, retries,
  best-validation checkpoints, early stopping or automatic resume.
- Save four diagnostics per checkpoint: legacy tile winner overlaps 64/128 and
  Gaussian probability average overlaps 64/128. Only Gaussian128 feeds forward.
  These are 312 inference maps from 78 fits, not 312 fits.

Warm loading is performed and audited explicitly before entering the unchanged
historical loop. Its permissive internal warm-start path is disabled because it
catches load errors and silently starts fresh. This adapter instead requires the
registered own-chain checkpoint, exact age/schema, strict load and matching
preceding final-weight digest. The historical `.pt` payload remains unchanged;
sidecars record the enforced warm-start policy and source checkpoint.

## Science retained

| Parameter | B_legacy_onehot | D_swept_onehot |
|---|---:|---:|
| Learning rate | .003 | .0018884888996818765 |
| Weight decay | .0001 | .000024045918836208763 |
| Focal gamma | 3 | 4.466366771693331 |
| Modern scale | .35 | 1.9062608521565076 |
| Previous scale | .35 | 1.8745283725702642 |
| Confidence gate | .50 | .40 |

Both modern and previous maps are one-hot encoded, vectors blended before scaling.
Teacher forcing .35/.08 blends the previous input toward MODERN, not observer
labels. Modern influence follows the original linear rule: 1 through 14,000 BP,
decays toward .1 at 60,000 BP, and is .8826086956521739 at 20,000 BP. Training,
inference, confidence gating, metadata and the preserved scalar temporal quirk
use the same age-specific influence. Modern-band scaling itself retains the
original rule; influence controls gating and teacher forcing. LR age gamma is 1.

The original unnumbered trainer SHA256 is
`5632d6cb611bc8d7c6b59684a659bc64d1e4b41c527d7ac7f853246f00b5e96a`.
Composite coefficients remain `[1,.3,.5,.3,.1]`, nondifferentiable temporal term
.18/threshold .60, batch 8, base-64 U-Net, gradient clip 1. Requested budget is
1500 optimizer updates; the original observation-weighted sparse mass threshold
30,000,000 retains the 675-update reduction. Actual budget/updates are recorded.
Main checkpoint is the final step. Ecological smoothing, differentiable temporal
loss, HNM, rare boost, specialist, oversampling, rare-centered windows, F1
confidence, distance loss and ensemble are explicitly off. Rare classes are still
computed dynamically at frequency <.03, including absent classes.

Raw targets remain `(votes+.05)/sum(votes+.05)`, alpha clipping
`clip(1+.4*votes,.8,6)`. Class statistics use unsmoothed observation-weighted soft
targets, capped votes 10, all eligible tiles before the seeded random 90/10 split,
with augmentation disabled during statistics. B/D share age-specific windows,
splits and class statistics. These are exploratory scores; separate ecological
validation runs remain necessary. Historical global climate normalization and
the pinned historical predictor files are reused.

## Vocabulary and ice

Preparation inventories ALL 39 age CSVs, label raster grids and cached dynamic
masks before creating the suite. All nonice output classes are retained, including
50 and 210. A different class SET at any age fails preparation for an explicit
policy decision; a different band order is aligned by class CODE. Input schema is
frozen using the output classes plus modern categories and prescribed ice 220.
Previous maps can contain any output code or ice 220. No class is removed because
its observed frequency is zero. A read-only source CSV inspection on 10 December
2026 found identical 15-class schemas (14 nonice classes) across these 39 ages;
Albedo preparation verifies its own actual copies.

`ICE(age) = dynamic(age)==1 OR original ALA_reclass.tif==220`.
Build a new effective union at each age. Ice overrides WATER over the entire grid:
220/-1 on all union ice, 255/-1 on remaining water. No learned ice output.
Supervision and statistics exclude ice; Dice excludes ice and technical padding
while retaining other legacy whole-tile treatment. Dynamic caches, modern map
and corrected observer labels are read-only.

The manifest must have the verified ICEM source identity, chronology, water-mask
hash and aligned grids; its actual per-age relative filenames are resolved and
hashed. Missing masks stop preparation. This package never generates masks and
does not guess names or extrapolate ages. Corrected raw labels stay on the servers.

## Execution and budget

One A100, 8 CPUs, 64 GB, maximum 12 h per age job. Two independent `afterok`
dependency chains allow at most two GPUs concurrently. Each failed job prevents
its downstream jobs from running; there is no cancellation or retry helper.
There are 78 jobs and an allocation ceiling of 936 GPU-hours. Prior 10 ka cold
snapshots took about two hours including four inferences; that is context, not a
runtime estimate for these warm chains. Preparation and full CPU preflight are
explicit foreground commands, and never submit GPU jobs.

All 39 age templates are prepared in advance with shared B/D supervision and
split metadata. Their modern-anchor inputs are PREPARATION placeholders only;
template execution is disabled. A worker binds its own predecessor receipts into
a new immutable runtime plan, repeats CPU forward/backward checks on the actual
feedback, then trains and writes completion receipts. Checkpoints, maps and
confidence are hash checked. Duplicate suite/age/submission guards persist on
failure. `chain-completed.json` is required before feedback is accepted.

## LOCAL WINDOWS POWERSHELL — upload source archive

```powershell
scp "C:/Users/lschild/Documents/ChatGPT/HPC set up/something-old-new-sequential-BD-bundle.tar.gz" lschild@albedo0.dmawi.de:~/
```

## ALBEDO BASH — prepare only

Run in the user's authenticated Albedo terminal. This may read a substantial
volume of data: every label raster and frozen input is checked, never staged
locally. Choose the new suite once and keep `SUITESEQ` in that terminal.

```bash
PROJECT=/albedo/work/projects/p_landcoverUNET/unet
CODESEQ=$(mktemp -d "$PROJECT/runs/oldnew_sequential_BD_code_XXXXXX")
tar -xzf "$HOME/something-old-new-sequential-BD-bundle.tar.gz" -C "$CODESEQ"
SUITESEQ="$PROJECT/runs/something_old_new_sequential_BD_$(date +%Y%m%d_%H%M%S)"
bash "$CODESEQ/prepare.sh" --suite "$SUITESEQ"
```

The default ice source plan includes the required `/suite/` component. To use an
explicit verified cache, append `--ice-manifest /actual/path/manifest.json` to
`prepare.sh`. A missing required age must be resolved separately, without
regenerating existing masks as part of this package.

## ALBEDO BASH — mandatory real-input CPU preflight

```bash
module load python/3.11.7
source "$PROJECT/.venv/bin/activate"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python -B "$SUITESEQ/control/sequential.py" preflight --suite "$SUITESEQ"
```

This checks both actual base-64 U-Nets at every age, with no optimizer updates.
Actual Albedo preparation, full-mask inventory and real-input preflight remain
pending at delivery. Local CPU fixture checks are not scientific results.

## ALBEDO BASH — status and submission preview

```bash
python -S "$SUITESEQ/control/status.py" --suite "$SUITESEQ"
bash "$SUITESEQ/control/submit.sh"
```

The final command only prints the 78-job dependency plan after verification.
An explicit future `--submit` is required to invoke Slurm. Code preparation does
not authorize cluster submission; no command to submit is part of this runbook.
Never rerun preparation into an existing suite or repeat a partial submission.

All future downloads belong beneath local workspace `predictions/`.
