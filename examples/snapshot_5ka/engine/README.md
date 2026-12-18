# Reviewer sensitivity experiment: independent D snapshots

Two label series at 2, 5, 10, 15 and 20 ka: ten independent fits, one seed
20261210. No submission is performed by building, extracting, preparing,
preflighting, or previewing this package. Existing experiments are untouched.

## Frozen design

- Model: D_swept_onehot from the existing B/D engine. Both map inputs are one-hot.
  LR .0018884888996818765; weight decay .000024045918836208763;
  focal gamma 4.466366771693331; modern scale 1.9062608521565076;
  previous scale 1.8745283725702642; confidence gate .40.
- All fits start from fresh weights and fresh AdamW. Every age uses the original
  ALA modern map as its previous-map anchor, reference age 0. No historical or
  newly reconstructed predecessor map, confidence, or checkpoint is loaded.
  Anchor confidence is a declared constant: 1 on valid ice-free modern land,
  otherwise -1. It is not learned confidence.
- Exactly 1500 optimizer updates per fit. Sparse reduction is disabled by
  explicitly passing min_valid_pixels=0 for scientific fits. Both actual optimizer
  counts and final checkpoint effective_steps must equal 1500, or the job fails.
- Normal labels default to
  `/albedo/work/projects/p_landcoverUNET/unet/data/observer_labels_corrected_20261210`.
  Reduced labels default to
  `/albedo/work/projects/p_landcoverUNET/unet/data/observer_labels_large_basins_20261216`.
  Each contains `LCov_AGE/vote_counts_new.tif` and `band_classes_new.csv`.
  Both sources are read-only and independently hashed. No old-label fallback.
  The mask is positive for observed pixels, matching the previous corrected-label
  schema. The user supplies the large-basin selection through these labels; this
  package does not select basins or establish their size threshold.
- Require matching class sets at all ages and across label series; align vote
  bands by class code. Never remove absent classes or silently invent missing
  bands. A schema discrepancy stops preparation for an explicit decision.
- Per age, assign the union of eligible tile coordinates to a seeded 90/10
  train/validation partition. Each series retains its own eligible tiles, but any
  shared tile has the same partition in both series. Empty partitions fail.
  Label-dependent frequencies, class weights and rare lists are recomputed from
  each series' own eligible tiles using unchanged legacy statistics, before the
  split. Matching seeds/schema gives paired initial network weights. Different
  label support can change minibatch sequences and teacher-forcing progress.
- These are exploratory random tile partitions, with possible overlapping edge
  windows. They are not independent spatial validation. Legacy training metrics
  are not held-out ecological scores. No new evaluation protocol is implied.
- Reuse pinned historical predictors and climate normalization. The original
  unnumbered trainer remains byte-for-byte unchanged, with source hash
  `5632d6cb611bc8d7c6b59684a659bc64d1e4b41c527d7ac7f853246f00b5e96a`.
  Existing guarded adapters retain batch8, base64 U-Net, gradient clip1,
  composite coefficients [1,.3,.5,.3,.1], final-step checkpoint, raw targets
  (votes+.05)/sum(votes+.05), alpha clip(1+.4*votes,.8,6), teacher forcing .35/.08
  toward MODERN, and the nondifferentiable legacy temporal term .18/.60.
  HNM, rare boost, specialist, oversampling, rare-centered windows, distance
  loss, F1 confidence, ensemble, ecological smoothing and differentiable temporal
  CE stay off. Dynamic rarity remains frequency<.03 including absent classes.
- Age-specific modern influence is 1 through14ka, .9804347826 at15ka and
  .8826086957 at20ka, applied consistently in training and inference.
- Ice is the existing verified dynamic mask at that age UNION modern ALA==220.
  Ice is excluded from supervision/statistics and Dice; technical padding is
  excluded from Dice; other legacy full-tile Dice behavior is retained. Ice has
  precedence over water: ice220/confidence-1; remaining water255/confidence-1.
  No new masks are generated. Missing cached ages stop preparation.
- Four maps from each final checkpoint: legacy tile winner overlap64/128 and
  Gaussian probability average overlap64/128 (tile256, sigma64). Total40 map/
  confidence pairs from10 fits. Primary output: `gaussian_overlap128`.

## Resource and task plan

One A100, 8 CPUs, 64GB, maximum12h per task. Ten tasks have no dependencies.
Default cap4 simultaneous GPUs, configurable1..10 at submission. Actual start
times depend on Slurm availability/account limits. Allocation ceiling120 GPUh;
this is not a runtime estimate. A failed task does not block the others. No
automatic retry, resume, cancellation or partial resubmission. Guards persist
after failures; inspect them rather than deleting them and rerunning blindly.

Array0..4 = normal labels at2000,5000,10000,15000,20000BP.
Array5..9 = large-basin labels at the same five ages.
All outputs are in `SUITE/fits/SERIES/AGE/results/D_swept_onehot/`.

## LOCAL WINDOWS POWERSHELL: upload code

```powershell
scp "C:/Users/lschild/Documents/ChatGPT/HPC set up/reviewer-snapshots-D-bundle.tar.gz" lschild@albedo0.dmawi.de:~/
```

## ALBEDO BASH: prepare (no submission)

Run the following blocks in the same authenticated terminal. Keep the printed
SUITEREVIEW path to restore that variable if the terminal closes.

```bash
PROJECT=/albedo/work/projects/p_landcoverUNET/unet
CODEREVIEW=$(mktemp -d "$PROJECT/runs/reviewer_snapshots_D_code_XXXXXX")
tar -xzf "$HOME/reviewer-snapshots-D-bundle.tar.gz" -C "$CODEREVIEW"
SUITEREVIEW="$PROJECT/runs/reviewer_snapshots_D_$(date +%Y%m%d_%H%M%S)"
bash "$CODEREVIEW/prepare.sh" --suite "$SUITEREVIEW"
printf 'Keep this suite path: %s\n' "$SUITEREVIEW"
```

If the transferred labels are elsewhere, append `--reduced-labels /actual/path`.
If ice discovery is unavailable, append `--ice-manifest /verified/cache/manifest.json`.
Default discovery uses the same verified historical-selected ice source plan as
the previous B/D package. Source inventory/grid/schema/hash checks run for all
five cached ages. No source rasters are copied to your Windows computer.

## ALBEDO BASH: mandatory real-input CPU preflight

```bash
module load python/3.11.7
source "$PROJECT/.venv/bin/activate"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
python -B "$SUITEREVIEW/control/snapshots.py" preflight --suite "$SUITEREVIEW"
```

This performs ten actual base64 U-Net CPU forward/backward checks on small crops
from the real prepared data, with no optimizer updates. Preparation can take time
because full source inputs are hashed and label support is inventoried.

## ALBEDO BASH: preview, then explicitly submit

```bash
bash "$SUITEREVIEW/control/submit.sh" --concurrency 4
```

After successful preparation, CPU preflight, and review of the printed plan:

```bash
bash "$SUITEREVIEW/control/submit.sh" --concurrency 4 --submit
```

The final command submits one ten-task array. To allow all ten fits concurrently,
use `--concurrency 10` in both preview and submission, subject to allocation limits.
Submission is guarded against duplicates and previously started fits.

## ALBEDO BASH: saved status and scheduler status

```bash
python -S "$SUITEREVIEW/control/status.py" --suite "$SUITEREVIEW"
squeue -u "$USER"
```

Saved status reports receipts, not live queue state. All future downloads belong
under local workspace `predictions/`. Local validation uses synthetic rasters and
tiny-network fits, not scientific runs. Real Albedo input preparation/preflight
remain required before submission.
