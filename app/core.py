"""Non-visual logic for the app: loading models/data, validating inputs, predicting.

Kept separate from the Streamlit layout so it is easy to test and explain.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C          # noqa: E402
from src import models as M          # noqa: E402

EARTH_PER_SUN = 109.1   # Sun radius in Earth radii (rounded)

# Friendly labels, units and HARD limits (values outside are rejected).
# Limits are a little wider than anything seen in the NASA table.
FIELDS = {
    "koi_period":    dict(label="Orbital period", unit="days", min=0.2, max=2000.0, step=0.1, fmt="%.4f",
                          help="Time between two dips (one orbit)."),
    "koi_duration":  dict(label="Transit duration", unit="hours", min=0.05, max=150.0, step=0.1, fmt="%.3f",
                          help="How long each dip lasts."),
    "koi_depth":     dict(label="Transit depth", unit="ppm", min=1.0, max=1_600_000.0, step=10.0, fmt="%.1f",
                          help="How much starlight is blocked, in parts per million (10,000 ppm = 1%)."),
    "koi_prad":      dict(label="Planet radius", unit="Earth radii", min=0.05, max=250_000.0, step=0.1, fmt="%.2f",
                          help="Size of the object, estimated from depth and star size."),
    "koi_teq":       dict(label="Equilibrium temperature", unit="K", min=20.0, max=16_000.0, step=10.0, fmt="%.0f",
                          help="Estimated temperature of the object."),
    "koi_insol":     dict(label="Insolation flux", unit="x Earth", min=0.001, max=12_000_000.0, step=1.0, fmt="%.2f",
                          help="Starlight received, relative to Earth (Earth = 1)."),
    "koi_impact":    dict(label="Impact parameter", unit="", min=0.0, max=110.0, step=0.01, fmt="%.3f",
                          help="Where it crosses the star: 0 = centre, ~1 = edge, >1 = grazing."),
    "koi_model_snr": dict(label="Signal-to-noise", unit="", min=0.1, max=10_000.0, step=1.0, fmt="%.1f",
                          help="Strength of the dip compared with the noise."),
    "koi_steff":     dict(label="Star temperature", unit="K", min=2500.0, max=16_000.0, step=10.0, fmt="%.0f",
                          help="Surface temperature of the star (Sun is about 5,772 K)."),
    "koi_slogg":     dict(label="Star surface gravity", unit="log10(cm/s²)", min=0.0, max=5.5, step=0.01, fmt="%.3f",
                          help="Sun is about 4.44. Giant stars are lower."),
    "koi_srad":      dict(label="Star radius", unit="Sun radii", min=0.1, max=250.0, step=0.01, fmt="%.3f",
                          help="Size of the star (Sun = 1)."),
    "koi_kepmag":    dict(label="Star brightness (Kepler mag)", unit="mag", min=6.0, max=21.0, step=0.1, fmt="%.3f",
                          help="Bigger number = fainter star."),
}

# Example cases: all from the TEST set, so the models never trained on them.
EXAMPLES = {
    "Kepler-22 b (confirmed, habitable-zone planet)": "K00087.01",
    "Kepler-442 b (confirmed, rocky habitable-zone planet)": "K04742.01",
    "K03800.01 (false positive: star eclipsing a star)": "K03800.01",
    "K01000.01 (false positive: small but suspicious)": "K01000.01",
    "Kepler-448 b (confirmed, borderline case)": "K00012.01",
}


def load_registry():
    return M.load_registry()


def load_pipeline(filename):
    return M.load_model(filename)


def load_split(name):
    """'train', 'test' or 'candidates' from data/processed."""
    return pd.read_csv(C.PROCESSED_DIR / f"{name}.csv")


def to_frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([values], columns=C.FEATURES)


def predict_proba(pipe, X: pd.DataFrame) -> np.ndarray:
    return pipe.predict_proba(X[C.FEATURES])[:, 1]


def expected_radius(depth_ppm, star_radius):
    """Planet radius implied by depth: Rp = Rs * sqrt(depth). Approximate (ignores limb darkening)."""
    return EARTH_PER_SUN * star_radius * np.sqrt(depth_ppm / 1e6)


def validate(values: dict):
    """Return (errors, warnings). Errors block prediction; warnings only inform."""
    errors, warnings = [], []
    for f in C.FEATURES:
        spec = FIELDS[f]
        v = values.get(f)
        if v is None or not np.isfinite(v):
            errors.append(f"{spec['label']} is missing.")
        elif not spec["min"] <= v <= spec["max"]:
            errors.append(f"{spec['label']} must be between {spec['min']:,} and {spec['max']:,} {spec['unit']}.")
    if errors:
        return errors, warnings

    exp = expected_radius(values["koi_depth"], values["koi_srad"])
    ratio = values["koi_prad"] / exp
    if not 0.5 <= ratio <= 2.0:
        warnings.append(f"Planet radius ({values['koi_prad']:.2f} Earth radii) does not match depth and star radius "
                        f"(they imply about {exp:.2f} Earth radii). Check the inputs.")
    if values["koi_impact"] > 1:
        warnings.append("Impact parameter > 1 means the object only grazes the star's edge.")
    if values["koi_depth"] > 50_000:
        warnings.append("Depth > 5% of starlight: deeper than any planet in front of a Sun-like star normally makes.")
    return errors, warnings


def physical_summary(values: dict):
    """Short, plain-language facts about the entered object."""
    r = values["koi_prad"]
    if r < 1.25:
        kind = "Earth-sized"
    elif r < 2:
        kind = "super-Earth"
    elif r < 6:
        kind = "Neptune-like"
    elif r < 15:
        kind = "Jupiter-like"
    elif r < 22:
        kind = "very large gas giant"
    else:
        kind = "too large to be a planet (star-sized)"
    return {"size class": kind,
            "radius vs Jupiter": f"{r / 11.21:.2f}×",
            "blocks": f"{values['koi_depth'] / 1e4:.3f}% of starlight",
            "temperature": f"{values['koi_teq']:.0f} K ({values['koi_teq'] - 273.15:.0f} °C)"}


# ------------------------------------------------------------------ Stage 4: reliability + explanations
import joblib                        # noqa: E402
from src import explain as E         # noqa: E402
from src import reliability as R     # noqa: E402


def load_reliability():
    return joblib.load(C.MODEL_DIR / "reliability.joblib")


def assess(rel, filename, p_raw, X: pd.DataFrame, calibrated=True):
    """Return dict with probability used, tau, status and unusual-feature names for ONE input row."""
    cal = rel["calibration"][filename]
    p_cal = float(cal["calibrator"].predict([p_raw])[0])
    p = p_cal if calibrated else float(p_raw)
    det = rel["detector"]
    unusual = bool(det.is_unusual(X)[0])
    return {"p": p, "p_raw": float(p_raw), "p_cal": p_cal, "tau": cal["tau"],
            "status": str(R.status(np.array([p_cal]), cal["tau"], np.array([unusual]))[0]),
            "distance": float(det.score(X)[0]), "distance_limit": det.threshold,
            "out_of_range": det.out_of_range(X.iloc[0])}


def assess_many(rel, filename, p_raw, X):
    cal = rel["calibration"][filename]
    p_cal = cal["calibrator"].predict(p_raw)
    return p_cal, R.status(p_cal, cal["tau"], rel["detector"].is_unusual(X))


def make_explainer(pipe, train):
    return E.Explainer(pipe, train)


def reasons(table, n=3):
    """Plain-language sentences for the top-n SHAP contributions."""
    out = []
    for _, r in table.head(n).iterrows():
        spec = FIELDS[r.feature]
        unit = f" {spec['unit']}" if spec["unit"] else ""
        out.append(f"**{spec['label']} = {fmt(r.value)}{unit}** pushes towards "
                   f"**{r['pushes towards']}** ({r.contribution:+.2f})")
    return out


def fmt(v):
    """Readable number: 5516 -> '5,516', 2.3412 -> '2.34', 0.000123 -> '0.000123'."""
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
