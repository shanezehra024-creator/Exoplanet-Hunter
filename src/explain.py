"""Advanced feature 1: SHAP explanations.

SHAP (Lundberg & Lee, 2017) splits one prediction into a contribution per
feature, so that

    base value + sum of contributions = model output for this KOI.

- Tree models (XGBoost, Random Forest): exact and fast TreeExplainer
  (Lundberg et al., 2020), run on the pipeline's preprocessed features.
  XGBoost contributions are in log-odds; Random Forest in probability.
- Other models (Logistic Regression, KNN, SVM): model-agnostic
  PermutationExplainer on the raw inputs, against a fixed background sample
  of training KOIs. Contributions are in probability. Approximate.

Each feature is transformed one-to-one by the pipeline, so a contribution
always belongs to exactly one of the 12 named inputs.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from . import config as C


class Explainer:
    def __init__(self, pipe, background: pd.DataFrame, n_background=50, seed=C.SEED):
        self.pipe = pipe
        self.prep = pipe.named_steps["prep"]
        self.model = pipe.named_steps["model"]
        self.is_tree = isinstance(self.model, (XGBClassifier, RandomForestClassifier))
        bg = background[C.FEATURES].dropna().sample(n_background, random_state=seed)
        if self.is_tree:
            self._exp = shap.TreeExplainer(self.model)
            self.units = "log-odds" if isinstance(self.model, XGBClassifier) else "probability"
        else:
            f = lambda X: pipe.predict_proba(pd.DataFrame(X, columns=C.FEATURES))[:, 1]
            self._exp = shap.PermutationExplainer(f, shap.maskers.Independent(bg.to_numpy()),
                                                  seed=seed)
            self.units = "probability"
        self.method = "TreeExplainer (exact)" if self.is_tree else "PermutationExplainer (approximate)"

    def explain(self, X: pd.DataFrame):
        """Return (values [n x 12], base value [n]) for raw input rows X."""
        X = X[C.FEATURES]
        if self.is_tree:
            sv = self._exp(self.prep.transform(X))
        else:
            sv = self._exp(X.to_numpy(), max_evals=500, silent=True)   # ~20 random permutations
        vals, base = np.asarray(sv.values), np.asarray(sv.base_values)
        if vals.ndim == 3:                         # RF returns both classes: keep "planet"
            vals, base = vals[..., 1], base[..., 1] if base.ndim == 2 else base
        return vals, np.broadcast_to(base, (len(X),)).astype(float)


def explanation_table(values_row, x_row: pd.Series, labels: dict):
    """One KOI's contributions as a sorted table with plain-language direction."""
    df = pd.DataFrame({"feature": C.FEATURES,
                       "label": [labels.get(f, f) for f in C.FEATURES],
                       "value": [x_row[f] for f in C.FEATURES],
                       "contribution": values_row})
    df["pushes towards"] = np.where(df.contribution > 0, "planet", "false positive")
    return df.reindex(df.contribution.abs().sort_values(ascending=False).index).reset_index(drop=True)


def topk_agreement(a, b, k=3):
    """Average share of the top-k features (by |SHAP|) that two explanations have in common."""
    ta = np.argsort(-np.abs(a), axis=1)[:, :k]
    tb = np.argsort(-np.abs(b), axis=1)[:, :k]
    return np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)])


def rowwise_spearman(a, b):
    """Spearman rank correlation of |SHAP| per row, averaged over rows."""
    from scipy.stats import spearmanr
    r = [spearmanr(np.abs(x), np.abs(y))[0] for x, y in zip(a, b)]
    return float(np.nanmean(r))
