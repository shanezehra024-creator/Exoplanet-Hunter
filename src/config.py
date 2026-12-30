"""Shared settings for the whole project (notebook + app use the same values)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "koi_cumulative_2026-12-12.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"

SEED = 42          # one fixed seed everywhere -> reproducible results
TEST_FOLDS = 5     # test set = 1 of 5 star-grouped folds (about 20%)

TARGET = "label"   # 1 = CONFIRMED planet, 0 = FALSE POSITIVE
GROUP = "kepid"    # star ID: used only to keep each star on one side of the split

# The 12 physical measurements the model is allowed to see.
FEATURES = [
    "koi_period",     # orbital period [days]
    "koi_duration",   # transit duration [hours]
    "koi_depth",      # transit depth [ppm]
    "koi_prad",       # planet radius [Earth radii]
    "koi_teq",        # equilibrium temperature [K]
    "koi_insol",      # insolation flux [Earth = 1]
    "koi_impact",     # impact parameter (0 = crosses star centre)
    "koi_model_snr",  # transit signal-to-noise
    "koi_steff",      # star temperature [K]
    "koi_slogg",      # star surface gravity [log10 cm/s^2]
    "koi_srad",       # star radius [Sun radii]
    "koi_kepmag",     # star brightness in Kepler band [mag]
]

# Heavily right-skewed, strictly positive features -> log10 before modelling.
LOG_FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad",
                "koi_teq", "koi_insol", "koi_model_snr", "koi_srad"]

# Features that must be > 0 to be physically valid (0 or negative -> missing).
POSITIVE_FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad",
                     "koi_teq", "koi_insol", "koi_model_snr", "koi_steff", "koi_srad"]

# Columns dropped on purpose, with the reason (shown in the notebook).
DROPPED = {
    "koi_score": "leakage: output of NASA's own vetting (Robovetter) score",
    "koi_pdisposition": "leakage: Kepler-only disposition, nearly the label itself",
    "koi_fpflag_nt": "leakage: false-positive flag set by vetting",
    "koi_fpflag_ss": "leakage: false-positive flag set by vetting",
    "koi_fpflag_co": "leakage: false-positive flag set by vetting",
    "koi_fpflag_ec": "leakage: false-positive flag set by vetting",
    "kepoi_name": "identifier",
    "kepler_name": "identifier; only planets get a Kepler name (direct leak)",
    "kepid": "identifier (kept only as the split group)",
    "koi_tce_delivname": "pipeline run name (vetting/process field)",
    "koi_tce_plnt_num": "detection order counter (ID-like)",
    "koi_time0bk": "time of first transit (a date, not a property)",
    "ra": "sky position, not physics; could let the model memorise sky regions",
    "dec": "sky position, not physics; could let the model memorise sky regions",
    "*_err1 / *_err2": "measurement uncertainties: koi_teq errors are 100% empty, "
                       "and keeping the app inputs to 12 values keeps it usable",
}
