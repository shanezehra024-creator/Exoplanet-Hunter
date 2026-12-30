"""Advanced feature 2: reliability warnings.

Three parts, each fitted on TRAINING data only:

1. Calibration (Niculescu-Mizil & Caruana, 2005; Guo et al., 2017).
   An isotonic regression maps the model's raw P(planet) to a calibrated one,
   learned from out-of-fold predictions of grouped 5-fold CV on the training set.
   "Calibrated" means: of all KOIs given 0.8, about 80% really are planets.

2. Unsure zone (selective classification / reject option: Chow, 1970;
   Geifman & El-Yaniv, 2017). If the calibrated probability is between
   1 - tau and tau, the case is flagged "unsure". tau is the smallest value
   for which the confident (non-flagged) out-of-fold cases reach the target
   accuracy (97%).

3. Unusual-input detection (k-nearest-neighbour distance, as in
   Sun et al., 2022). Distance from the input to its k-th nearest training KOI
   in the model's scaled feature space. If larger than the 99th percentile of
   the same distance among training KOIs, the input is "unusual": the model
   saw almost nothing like it, so its answer is an extrapolation.
   A per-feature range check (outside the training 0.5-99.5 percentiles)
   says *which* inputs are unusual.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

from . import config as C
from . import models as M

TARGET_ACCURACY = 0.97
OOD_QUANTILE = 0.99
K_NEIGHBOURS = 10


# ------------------------------------------------------------------ calibration
def oof_proba(pipe, X, y, groups):
    """Out-of-fold P(planet) on the training set (each row predicted by a model that never saw its star)."""
    p = clone(pipe)
    M.finalize(p.named_steps["model"])
    return cross_val_predict(p, X, y, groups=groups, cv=M.grouped_cv(), method="predict_proba",
                             n_jobs=-1)[:, 1]


def fit_calibrator(oof, y):
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, y)


def choose_tau(p_cal, y, target=TARGET_ACCURACY):
    """Smallest confidence cut tau whose confident cases reach the target accuracy."""
    y = np.asarray(y)
    conf = np.maximum(p_cal, 1 - p_cal)
    pred = (p_cal >= 0.5).astype(int)
    for tau in np.arange(0.50, 1.0001, 0.01):
        keep = conf >= tau
        if keep.sum() and (pred[keep] == y[keep]).mean() >= target:
            return round(float(tau), 2)
    return 1.0


def is_unsure(p_cal, tau):
    return np.maximum(p_cal, 1 - p_cal) < tau


# ------------------------------------------------------------------ metrics
def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(p, y, n_bins=10):
    """Expected calibration error: average |predicted - observed| over equal-width bins, weighted by size."""
    p, y = np.asarray(p), np.asarray(y)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability_curve(p, y, n_bins=10):
    p, y = np.asarray(p), np.asarray(y)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = [(p[bins == b].mean(), y[bins == b].mean(), (bins == b).sum())
            for b in range(n_bins) if (bins == b).any()]
    return pd.DataFrame(rows, columns=["mean predicted", "fraction planets", "n"])


# ------------------------------------------------------------------ unusual inputs
class UnusualInputDetector:
    def __init__(self, k=K_NEIGHBOURS, quantile=OOD_QUANTILE):
        self.k, self.quantile = k, quantile

    def fit(self, prep, X_train: pd.DataFrame):
        """prep = the fitted preprocessing pipeline (log -> impute -> scale) of the final model."""
        self.prep = prep
        Z = prep.transform(X_train[C.FEATURES])
        self.nn = NearestNeighbors(n_neighbors=self.k + 1).fit(Z)
        d, _ = self.nn.kneighbors(Z)
        self.train_scores = d[:, self.k]                       # skip itself (distance 0)
        self.threshold = float(np.quantile(self.train_scores, self.quantile))
        self.lo = X_train[C.FEATURES].quantile(0.005)
        self.hi = X_train[C.FEATURES].quantile(0.995)
        return self

    def score(self, X: pd.DataFrame):
        d, _ = self.nn.kneighbors(self.prep.transform(X[C.FEATURES]), n_neighbors=self.k)
        return d[:, -1]

    def is_unusual(self, X):
        return self.score(X) > self.threshold

    def out_of_range(self, x_row: pd.Series):
        """Names of features outside the central 99% of training values."""
        return [f for f in C.FEATURES if x_row[f] < self.lo[f] or x_row[f] > self.hi[f]]


def status(p_cal, tau, unusual):
    """'unusual' beats 'unsure' beats 'confident'."""
    return np.where(unusual, "unusual", np.where(is_unsure(p_cal, tau), "unsure", "confident"))
