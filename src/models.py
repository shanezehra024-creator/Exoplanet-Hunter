"""Model definitions, tuning and evaluation.

Every model is a scikit-learn Pipeline:
    log10 (fixed) -> median imputer -> standard scaler -> classifier
so the imputer and scaler are fitted on training data only, and the saved
pipeline can be used directly by the app on raw user inputs.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedGroupKFold)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from . import config as C


# ----------------------------------------------------------------- preprocessing
def _log10_cols(X):
    X = pd.DataFrame(X, columns=C.FEATURES).copy()
    for col in C.LOG_FEATURES:
        X[col] = np.log10(X[col])
    return X


def make_preprocessor():
    return Pipeline([
        ("log", FunctionTransformer(_log10_cols, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])


def make_pipeline(estimator):
    return Pipeline([("prep", make_preprocessor()), ("model", estimator)])


# ----------------------------------------------------------------- the five models
# name -> (estimator, search space, search type, the "main setting" the app exposes)
def model_specs(seed=C.SEED):
    return {
        "Logistic Regression": dict(
            est=LogisticRegression(max_iter=5000, random_state=seed),
            space={"model__C": [0.01, 0.1, 1, 10, 100],
                   "model__class_weight": [None, "balanced"]},
            search="grid", knob="model__C", knob_label="Regularisation C",
            knob_values=[0.01, 1, 100]),
        "KNN": dict(
            est=KNeighborsClassifier(),
            space={"model__n_neighbors": [5, 11, 21, 31, 51],
                   "model__weights": ["uniform", "distance"],
                   "model__p": [1, 2]},
            search="grid", knob="model__n_neighbors", knob_label="Neighbours k",
            knob_values=[5, 21, 51]),
        "SVM": dict(
            est=SVC(kernel="rbf", random_state=seed),
            space={"model__C": [0.3, 1, 3, 10, 30],
                   "model__gamma": ["scale", 0.03, 0.1, 0.3],
                   "model__class_weight": [None, "balanced"]},
            search="random", knob="model__C", knob_label="Margin penalty C",
            knob_values=[0.3, 3, 30]),
        "Random Forest": dict(
            est=RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
            space={"model__max_depth": [None, 6, 10, 16],
                   "model__min_samples_leaf": [1, 3, 5],
                   "model__max_features": ["sqrt", 0.5],
                   "model__class_weight": [None, "balanced"]},
            search="random", knob="model__max_depth", knob_label="Max tree depth",
            knob_values=[6, 10, None]),
        "XGBoost": dict(
            est=XGBClassifier(random_state=seed, n_jobs=-1, eval_metric="logloss",
                              tree_method="hist"),
            space={"model__n_estimators": [200, 400, 800],
                   "model__max_depth": [3, 5, 7],
                   "model__learning_rate": [0.03, 0.1],
                   "model__subsample": [0.8, 1.0],
                   "model__colsample_bytree": [0.8, 1.0],
                   "model__min_child_weight": [1, 5]},
            search="random", knob="model__max_depth", knob_label="Max tree depth",
            knob_values=[3, 5, 7]),
    }


def grouped_cv(seed=C.SEED):
    """5 folds on the TRAINING set, each star in one fold only."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)


def tune(name, spec, X, y, groups, n_iter=30, seed=C.SEED):
    """Grid / random search with grouped 5-fold CV, scored by ROC-AUC."""
    pipe = make_pipeline(spec["est"])
    common = dict(scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
                  return_train_score=True,
                  refit="roc_auc", cv=grouped_cv(seed), n_jobs=-1)
    if spec["search"] == "grid":
        search = GridSearchCV(pipe, spec["space"], **common)
    else:
        search = RandomizedSearchCV(pipe, spec["space"], n_iter=n_iter,
                                    random_state=seed, **common)
    t = time.time()
    search.fit(X, y, groups=groups)
    search.elapsed_ = time.time() - t
    return search


def finalize(estimator):
    """SVC needs probability=True for predict_proba in the app."""
    if isinstance(estimator, SVC):
        estimator.set_params(probability=True)
    return estimator


# ----------------------------------------------------------------- evaluation
def metrics(y_true, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": roc_auc_score(y_true, proba)}


def bootstrap_ci(y_true, proba, metric="f1", n=1000, seed=C.SEED, threshold=0.5):
    """95% interval of a test metric by resampling the test rows."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true); proba = np.asarray(proba)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].min() == y_true[i].max():
            continue
        vals.append(metrics(y_true[i], proba[i], threshold)[metric])
    return np.percentile(vals, [2.5, 97.5])


def conf_matrix(y_true, proba, threshold=0.5):
    return confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])


# ----------------------------------------------------------------- saving
def slug(text):
    return str(text).lower().replace(" ", "_")


def save_model(pipe, model_name, config_name):
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = C.MODEL_DIR / f"{slug(model_name)}__{slug(config_name)}.joblib"
    joblib.dump(pipe, path)
    return path.name


def save_registry(registry):
    with open(C.MODEL_DIR / "registry.json", "w") as f:
        json.dump(registry, f, indent=2, default=str)


def load_registry():
    with open(C.MODEL_DIR / "registry.json") as f:
        return json.load(f)


def load_model(filename):
    return joblib.load(C.MODEL_DIR / filename)
