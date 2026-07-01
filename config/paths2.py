# config/paths.py
from pathlib import Path

# ─── base directories ───
DATA_ROOT   = Path("/inputdata")
PALEO_ROOT  = DATA_ROOT / "paleo"
MODERN_DIR  = PALEO_ROOT / "modern"
HELPERS_DIR = DATA_ROOT / "helpers"

# ─── modern data (2020, Alaskan extent) ───
MODERN_LC_TIF  = MODERN_DIR / "ALA_reclass.tif"      # reclassified CCI land cover
MODERN_ENVI_TIF = MODERN_DIR / "all_ENVI_ALA_masked.tif"  # 12-band climate/orographic

# ─── ecological distance matrix (all classes) ───
DIST_CSV = HELPERS_DIR / "LC_complete.csv"

# ─── paleo time slices ───
#   each LCov_<year>/ contains: vote_counts.tif, band_classes.csv
#   use paleo_timeslice_dir(year) to get the path
def paleo_timeslice_dir(year: int | str) -> Path:
    return PALEO_ROOT / f"LCov_{year}"


def _first_readable(paths: list[Path]) -> Path:
    """Return first existing+readable file from candidates, else first candidate."""
    for p in paths:
        try:
            if p.exists() and p.is_file() and p.stat().st_size >= 0:
                with open(p, "rb"):
                    pass
                return p
        except (PermissionError, OSError):
            continue
    return paths[0]

def paleo_label_tif(year: int | str) -> Path:
    d = paleo_timeslice_dir(year)
    return _first_readable([
        d / "vote_counts_new.tif",
        d / "vote_counts.tif",
    ])

def paleo_band_csv(year: int | str) -> Path:
    d = paleo_timeslice_dir(year)
    return _first_readable([
        d / "band_classes_new.csv",
        d / "band_classes.csv",
    ])

def list_timeslices() -> list[str]:
    """Return sorted list of available time slice names (e.g. '1000', '-1000')."""
    names = [d.name.replace("LCov_", "") for d in PALEO_ROOT.glob("LCov_*") if d.is_dir()]
    return sorted(names, key=lambda x: float(x))

# ─── legacy single-timeslice shortcuts (for quick testing) ───
DEFAULT_TIMESLICE = "1000"
LABEL_TIF    = paleo_label_tif(DEFAULT_TIMESLICE)
BAND_CSV     = paleo_band_csv(DEFAULT_TIMESLICE)
INPUT_TIF    = MODERN_ENVI_TIF      # 12-band climate input
SEA_MASK_TIF = MODERN_DIR / "water_mask.tif"

# ─── old GPT_test paths (kept for backward compat) ───
#OLD_BASE = Path("/bioing/user/lschild/FOUNA/tgs_test/data/GPT_test")

# ─── model / output dirs ───
OUT_DIR = "/outputdata"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── constants ───
N_INPUT_BANDS = 13          # 12 climate + 1 modern LC
TILE_SIZE     = 256
OVERLAP       = 0

# Dirichlet smoothing defaults
DIRICHLET_PRIOR = 0.8
DIRICHLET_BETA = 0.4
DIRICHLET_ALPHA_MIN = 0.8
DIRICHLET_ALPHA_MAX = 6.0
