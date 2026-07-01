"""
Bayesian hyperparameter sweep for timeslices 11000–15000.

Strategy:
  - Optuna TPE sampler (Bayesian optimisation)
  - SQLite storage → resumable (Ctrl+C safe)
  - n_gpus parallel workers, each dedicated to 1 GPU
  - 20 trials per GPU by default (total = n_gpus × 20)
  - 30 CPUs divided equally across parallel workers
  - Year 11000 always warm-starts from --ref-dir (outputs_timeslices_2505)

Metric optimised: mean balanced accuracy over slices 11000–15000

Usage
-----
# First run (auto-detect GPUs, 20 trials/GPU):
  python tools/sweep_timeslices.py --sweep-dir /path/to/sweep_dir

# Specific ref dir:
  python tools/sweep_timeslices.py \\
      --sweep-dir /path/to/sweep_dir \\
      --ref-dir /bioing/user/lschild/FOUNA/tgs_test/data/outputs_timeslices_2505

# Smoke-test (1 trial/GPU):
  python tools/sweep_timeslices.py --sweep-dir /tmp/ts_sweep_test --n-trials-per-gpu 1

# Resume after Ctrl+C (re-run same command, study is loaded from SQLite):
  python tools/sweep_timeslices.py --sweep-dir /path/to/sweep_dir
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import optuna
from optuna.samplers import TPESampler


# ─── constants ───────────────────────────────────────────────────────────────

SWEEP_SLICES      = [11000, 12000, 13000, 14000, 15000]
TOTAL_CPUS        = 30          # shared budget across all parallel workers
STUDY_NAME        = "ts_sweep_11k15k"
TRAIN_SCRIPT      = Path(__file__).parent.parent / "train_timeslices.py"
# Default Python: FOUNA_ENV conda env (not sys.executable which may be a venv)
DEFAULT_PYTHON    = "/home/guest/jowals001/miniconda3/envs/FOUNA_ENV/bin/python"

# File patterns to symlink from ref_dir for each pre-sweep anchor year.
# All TIF/PT files for years strictly before min(SWEEP_SLICES) are discovered
# automatically at runtime by scanning ref_dir.
ANCHOR_TIF_PATTERNS = [
    "landcover_LCov{year}_predicted.tif",
    "landcover_LCov{year}_confidence.tif",
    "landcover_LCov{year}_confidence_f1blend.tif",
    "unet_LCov{year}_chain_final.pt",
    "unet_LCov{year}_rare_specialist_final.pt",
]


# ─── hyperparameter search space ─────────────────────────────────────────────

def sample_hparams(trial: optuna.Trial) -> dict:
    """Sample one set of hyperparameters."""
    return {
        "steps":               trial.suggest_int  ("steps",               800,  2500),
        "conf_gate":           trial.suggest_float("conf_gate",           0.30,  0.75),
        "focal_gamma":         trial.suggest_float("focal_gamma",         1.0,   5.0),
        "lambda_temporal":     trial.suggest_float("lambda_temporal",     0.05,  0.40),
        "tf_start":            trial.suggest_float("tf_start",            0.20,  0.60),
        "tf_end":              trial.suggest_float("tf_end",              0.02,  0.20),
        "modern_band_scale":   trial.suggest_float("modern_band_scale",   0.15,  0.60),
        "prev_band_scale":     trial.suggest_float("prev_band_scale",     0.15,  0.60),
        "class_weight_power":  trial.suggest_float("class_weight_power",  0.5,   2.0),
        "use_f1_confidence":   trial.suggest_categorical("use_f1_confidence", [True, False]),
    }


def hparams_to_flags(hp: dict) -> list[str]:
    """Convert sampled dict → CLI flags for train_timeslices.py."""
    flags = [
        "--steps",             str(hp["steps"]),
        "--conf-gate",         f"{hp['conf_gate']:.4f}",
        "--focal-gamma",       f"{hp['focal_gamma']:.4f}",
        "--lambda-temporal",   f"{hp['lambda_temporal']:.4f}",
        "--tf-start",          f"{hp['tf_start']:.4f}",
        "--tf-end",            f"{hp['tf_end']:.4f}",
        "--modern-band-scale", f"{hp['modern_band_scale']:.4f}",
        "--prev-band-scale",   f"{hp['prev_band_scale']:.4f}",
        "--class-weight-power",f"{hp['class_weight_power']:.4f}",
    ]
    if hp["use_f1_confidence"]:
        flags.append("--use-f1-confidence")
    return flags


# ─── trial setup ─────────────────────────────────────────────────────────────

def setup_trial_dir(
    trial_dir: Path,
    ref_dir: Path,
    sweep_slices: list[int],
    anchor_year: int = 10000,
) -> None:
    """
    Create trial output directory and symlink the anchor_year files from ref_dir.

    The chain is explicitly set to [anchor_year, *sweep_slices] via the
    --chain-slices flag, so each sweep slice uses the previous sweep slice as
    its predecessor (e.g. 11000←10000, 12000←11000, ...).  Only the anchor
    year's prediction + checkpoint need to exist up front; every other slice
    is produced during the trial.
    """
    trial_dir.mkdir(parents=True, exist_ok=True)

    linked = 0
    for pattern in ANCHOR_TIF_PATTERNS:
        suffix = pattern.format(year=anchor_year)
        src  = ref_dir / suffix
        dest = trial_dir / suffix
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        if src.exists():
            dest.symlink_to(src)
            linked += 1

    if linked == 0:
        print(
            f"  [sweep] WARNING: no anchor files for year {anchor_year} in {ref_dir}",
            flush=True,
        )
    else:
        print(
            f"  [sweep] Anchor={anchor_year}: {linked} files symlinked  "
            f"(chain: {anchor_year} → {' → '.join(str(s) for s in sweep_slices)})",
            flush=True,
        )


def read_metric(trial_dir: Path, sweep_slices: list[int]) -> float:
    """
    Parse timeslice_training_log.csv and return mean bal_acc over sweep slices.
    Returns NaN if log missing, incomplete, or all values are empty.
    """
    import csv
    import math

    log_path = trial_dir / "timeslice_training_log.csv"
    if not log_path.exists():
        return float("nan")

    bal_accs = []
    with open(log_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                year = int(row["year"])
            except (KeyError, ValueError):
                continue
            if year not in sweep_slices:
                continue
            if row.get("status", "") != "done":
                continue
            val = row.get("bal_acc", "").strip()
            try:
                bal_accs.append(float(val))
            except ValueError:
                pass

    if not bal_accs:
        return float("nan")
    return sum(bal_accs) / len(bal_accs)


# ─── objective ───────────────────────────────────────────────────────────────

def make_objective(sweep_dir: Path, ref_dir: Path, n_gpus: int, workers_per_trial: int, sweep_slices: list[int], anchor_year: int = 10000, python: str = DEFAULT_PYTHON):
    """Return an Optuna objective closure capturing sweep configuration."""

    def objective(trial: optuna.Trial) -> float:
        hp         = sample_hparams(trial)
        trial_dir  = sweep_dir / f"trial_{trial.number:04d}"
        gpu_id     = trial.number % n_gpus

        print(f"\n{'='*70}", flush=True)
        print(f"[Trial {trial.number:03d}] GPU={gpu_id}  dir={trial_dir.name}", flush=True)
        for k, v in hp.items():
            print(f"  {k}: {v}", flush=True)
        print(flush=True)

        setup_trial_dir(trial_dir, ref_dir, sweep_slices, anchor_year=anchor_year)

        slices_str = [str(s) for s in sweep_slices]
        # Chain = anchor + sweep slices → each slice's predecessor is the prior
        # sweep slice (e.g. 11000←10000, 12000←11000, ...) regardless of the
        # native 500-year data spacing.
        chain_str = [str(anchor_year)] + slices_str
        cmd = [
            python, str(TRAIN_SCRIPT),
            "--slices", *slices_str,
            "--chain-slices", *chain_str,
            "--out-dir", str(trial_dir),
            "--workers", str(workers_per_trial),
            "--no-skip",        # always retrain — no skipping within a trial
            *hparams_to_flags(hp),
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"   # flush child print() immediately to log

        # Stream subprocess output live to the trial log file so progress is
        # visible during the run (tail -f trial_XXXX/train_stdout.log).
        log_file = trial_dir / "train_stdout.log"
        t0 = time.time()
        returncode = None
        try:
            with open(log_file, "w", buffering=1) as lf:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                returncode = proc.wait()
        except Exception as exc:
            print(f"  [Trial {trial.number}] subprocess exception: {exc}", flush=True)
            return float("nan")

        elapsed = time.time() - t0

        if returncode != 0:
            print(
                f"  [Trial {trial.number}] FAILED (exit {returncode}) in {elapsed:.0f}s",
                flush=True,
            )
            # Print last 30 lines to console for quick debug
            try:
                lines = log_file.read_text().splitlines()
            except OSError:
                lines = []
            for ln in lines[-30:]:
                print("  " + ln, flush=True)
            return float("nan")

        metric = read_metric(trial_dir, sweep_slices)
        print(
            f"  [Trial {trial.number}] DONE in {elapsed:.0f}s — "
            f"mean bal_acc={metric:.4f}  (slices: {sweep_slices})",
            flush=True,
        )
        if metric != metric:   # NaN
            print(f"  [Trial {trial.number}] WARNING: metric is NaN", flush=True)
        return metric

    return objective


# ─── post-sweep summary ───────────────────────────────────────────────────────

def save_sweep_results(study: optuna.Study, sweep_dir: Path) -> None:
    import csv

    rows = []
    for t in study.trials:
        row = {"trial": t.number, "score": t.value, "state": t.state.name}
        row.update(t.params)
        rows.append(row)

    if not rows:
        return

    out_csv = sweep_dir / "sweep_results.csv"
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n✓ Sweep results: {out_csv}")


def print_summary(study: optuna.Study) -> None:
    completed = [t for t in study.trials if t.value is not None and t.value == t.value]
    if not completed:
        print("\nKeine abgeschlossenen Trials.")
        return

    best = study.best_trial
    print(f"\n{'='*70}")
    print(f"  SWEEP SUMMARY — {len(completed)} Trials abgeschlossen")
    print(f"  Bestes Trial:  #{best.number}")
    print(f"  Beste Metrik:  mean bal_acc = {best.value:.4f}")
    print(f"  Parameter:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")
    print(f"{'='*70}")

    # Hyperparameter importance (requires scikit-learn)
    try:
        importances = optuna.importance.get_param_importances(study)
        print("\n  Parameter-Wichtigkeit:")
        for param, imp in sorted(importances.items(), key=lambda x: -x[1]):
            bar = "█" * int(imp * 40)
            print(f"    {param:<25s} {imp:.3f}  {bar}")
    except Exception as exc:
        print(f"\n  (Importance-Berechnung nicht verfügbar: {exc})")

    # Reproduce best run command
    best_flags = hparams_to_flags(best.params)
    slices_str = " ".join(str(s) for s in SWEEP_SLICES)
    print(f"\n  Bestes Trial reproduzieren:")
    print(f"    python train_timeslices.py \\")
    print(f"      --slices {slices_str} \\")
    for i in range(0, len(best_flags), 2):
        suffix = " \\" if i + 2 < len(best_flags) else ""
        if i + 1 < len(best_flags):
            print(f"      {best_flags[i]} {best_flags[i+1]}{suffix}")
        else:
            print(f"      {best_flags[i]}{suffix}")


# ─── main ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bayesian hyperparameter sweep for timeslices 11k–15k",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--sweep-dir", type=Path, required=True,
        help="Root directory for sweep output (trial subdirs + study DB + results CSV)",
    )
    p.add_argument(
        "--ref-dir", type=Path,
        default=Path("/bioing/user/lschild/FOUNA/tgs_test/data/outputs_timeslices_2505"),
        help="Directory containing year-10000 anchor TIFs and checkpoint",
    )
    p.add_argument(
        "--n-trials-per-gpu", type=int, default=20,
        help="Number of Optuna trials per GPU (total = n_gpus × this)",
    )
    p.add_argument(
        "--slices", type=int, nargs="+",
        default=SWEEP_SLICES,
        help="Timeslice years to train and evaluate (default: 11000 12000 13000 14000 15000)",
    )
    p.add_argument(
        "--total-cpus", type=int, default=TOTAL_CPUS,
        help="Total CPU budget shared across parallel trials",
    )
    p.add_argument(
        "--anchor-year", type=int, default=10000,
        help=(
            "Year from --ref-dir to use as chain entry point. "
            "All years between anchor and min(--slices) will point to anchor's "
            "prediction (i.e. the first sweep slice uses anchor as predecessor)."
        ),
    )
    p.add_argument(
        "--study-name", type=str, default=STUDY_NAME,
        help="Optuna study name (used as DB key — change to start a fresh study)",
    )
    p.add_argument(
        "--python", type=str, default=DEFAULT_PYTHON,
        help="Python interpreter used to run train_timeslices.py subprocesses (must have torch/FOUNA_ENV)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── GPU detection ──────────────────────────────────────────────────────
    try:
        import torch
        n_gpus = torch.cuda.device_count()
    except ImportError:
        n_gpus = 0
    if n_gpus == 0:
        print("[sweep] No GPUs detected — running on CPU with 1 parallel worker.")
        n_gpus = 1

    total_trials      = n_gpus * args.n_trials_per_gpu
    workers_per_trial = max(1, args.total_cpus // n_gpus)

    print(f"\n{'='*70}")
    print(f"  Hyperparameter Sweep — Timeslices {args.slices}")
    print(f"  GPUs:            {n_gpus}")
    print(f"  Trials total:    {total_trials}  ({args.n_trials_per_gpu} per GPU)")
    print(f"  Workers/Trial:   {workers_per_trial}  ({args.total_cpus} total CPUs)")
    print(f"  Sweep dir:       {args.sweep_dir}")
    print(f"  Ref dir:         {args.ref_dir}")
    print(f"  Anchor year:     {args.anchor_year}  (intermediates → anchor)")
    print(f"  Study:           {args.study_name}")
    print(f"{'='*70}\n")

    args.sweep_dir.mkdir(parents=True, exist_ok=True)

    # Verify anchor year exists in ref_dir
    anchor_pred = args.ref_dir / f"landcover_LCov{args.anchor_year}_predicted.tif"
    if not anchor_pred.exists():
        print(f"[sweep] WARNING: anchor file not found: {anchor_pred}")

    # ── Optuna study (SQLite = resumable) ──────────────────────────────────
    storage_url = f"sqlite:///{args.sweep_dir / 'sweep.db'}"
    sampler     = TPESampler(seed=42)

    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_url,
        sampler=sampler,
        direction="maximize",
        load_if_exists=True,    # resume automatically if study already in DB
    )

    already_done = len([t for t in study.trials if t.value is not None])
    remaining    = max(0, total_trials - already_done)
    print(f"[sweep] Trials already completed: {already_done}, remaining: {remaining}")

    if remaining == 0:
        print("[sweep] All trials already completed — printing summary only.")
        print_summary(study)
        save_sweep_results(study, args.sweep_dir)
        return

    objective = make_objective(
        sweep_dir=args.sweep_dir,
        ref_dir=args.ref_dir,
        n_gpus=n_gpus,
        workers_per_trial=workers_per_trial,
        sweep_slices=args.slices,
        anchor_year=args.anchor_year,
        python=args.python,
    )

    # n_jobs=n_gpus → Optuna runs n_gpus parallel objective calls (thread-based)
    # SQLite storage is thread-safe for this use case
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        study.optimize(
            objective,
            n_trials=remaining,
            n_jobs=n_gpus,
            show_progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[sweep] Interrupted — saving results so far.")

    # ── save + print ───────────────────────────────────────────────────────
    save_sweep_results(study, args.sweep_dir)
    print_summary(study)


if __name__ == "__main__":
    main()
