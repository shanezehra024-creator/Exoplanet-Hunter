"""Loading, cleaning and splitting the Kepler KOI table.

Only *fixed* rules live here (no statistics learned from data), so it is safe
to apply them before the train/test split. Anything learned from data
(imputation medians, scaling) lives in the model pipeline and is fitted on
training data only.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Read the NASA CSV (header lines start with '#')."""
    return pd.read_csv(path, comment="#")


def mark_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """Physically impossible values (<= 0 for positive quantities) -> NaN."""
    df = df.copy()
    for col in C.POSITIVE_FEATURES:
        df.loc[df[col] <= 0, col] = np.nan
    return df


def clean(raw: pd.DataFrame):
    """Return (labelled, candidates, report).

    labelled   : CONFIRMED / FALSE POSITIVE rows used for training and testing
    candidates : CANDIDATE rows kept aside as 'unsolved cases' for the app
    report     : dict of counts, used in the notebook and PROGRESS.md
    """
    rep = {"raw_rows": len(raw), "raw_cols": raw.shape[1],
           "exact_duplicate_rows": int(raw.duplicated().sum()),
           "duplicate_koi_names": int(raw["kepoi_name"].duplicated().sum())}

    df = raw.drop_duplicates()
    df = mark_invalid(df)
    rep["invalid_set_to_nan"] = int(
        (raw[C.POSITIVE_FEATURES] <= 0).sum().sum())

    # Rows with no transit/star fit at all (>= half the features missing).
    # These are nearly all false positives, so keeping them would teach the
    # model "missing = fake", which is a vetting artefact, not physics.
    n_missing = df[C.FEATURES].isna().sum(axis=1)
    no_fit = n_missing >= len(C.FEATURES) // 2
    rep["dropped_no_fit_rows"] = int(no_fit.sum())
    rep["dropped_no_fit_by_class"] = (
        df.loc[no_fit, "koi_disposition"].value_counts().to_dict())
    df = df[~no_fit]

    keep = ["kepid", "kepoi_name", "koi_disposition"] + C.FEATURES
    df = df[keep]

    candidates = df[df["koi_disposition"] == "CANDIDATE"].copy()
    labelled = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    labelled[C.TARGET] = (labelled["koi_disposition"] == "CONFIRMED").astype(int)

    rep["labelled_rows"] = len(labelled)
    rep["labelled_stars"] = int(labelled["kepid"].nunique())
    rep["confirmed"] = int(labelled[C.TARGET].sum())
    rep["false_positive"] = int((labelled[C.TARGET] == 0).sum())
    rep["candidate_rows"] = len(candidates)
    rep["remaining_missing_cells"] = int(labelled[C.FEATURES].isna().sum().sum())
    return labelled.reset_index(drop=True), candidates.reset_index(drop=True), rep


def log_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Fixed log10 on skewed positive features (no learned parameters)."""
    X = X.copy()
    for col in C.LOG_FEATURES:
        X[col] = np.log10(X[col])
    return X


def split_by_star(labelled: pd.DataFrame, seed=C.SEED):
    """Stratified + grouped split: no star appears in both train and test.

    We build 5 folds where each star stays in one fold and the class balance
    is kept similar, then use fold 0 as the test set (about 20%).
    """
    sgkf = StratifiedGroupKFold(n_splits=C.TEST_FOLDS, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(labelled, labelled[C.TARGET], labelled[C.GROUP]))
    train, test = labelled.iloc[train_idx], labelled.iloc[test_idx]
    assert not set(train[C.GROUP]) & set(test[C.GROUP]), "star leak between splits"
    return train.reset_index(drop=True), test.reset_index(drop=True)
