"""Builds notebooks/exoplanet_hunter.ipynb from the cell list below.

Run:  python tools/build_notebook.py   then execute the notebook.
(Editing the notebook directly in Jupyter is fine too; this script is just
how it was first generated.)
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ---------------------------------------------------------------- intro
md(r"""
# Exoplanet Hunter: "Planet or Fake?"

**Problem.** NASA's Kepler telescope watched ~150,000 stars for tiny dips in brightness.
A dip can be a planet passing in front of its star (a *transit*), or a *false positive*
(for example two stars eclipsing each other, or light from a nearby star).
Each flagged dip is a **Kepler Object of Interest (KOI)**.

**Objective.** Predict from the *physical measurements* of a dip whether it is a
**CONFIRMED planet (1)** or a **FALSE POSITIVE (0)**: binary classification on structured data.

**Data.** NASA Exoplanet Archive, Kepler Objects of Interest *cumulative* table
(DOI [10.26133/NEA4](https://doi.org/10.26133/NEA4)).
Retrieved as CSV from
`https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+cumulative&format=csv`
(the archive's file header records the download time, see below).

**Key features.** 12 measurements: orbital period, transit duration, transit depth,
planet radius, equilibrium temperature, insolation, impact parameter, signal-to-noise,
star temperature, star surface gravity, star radius and star brightness.

CANDIDATE rows (not yet solved by astronomers) are kept **out** of training and testing,
and used later in the app as "unsolved cases".
""")

code(r"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))   # so `src` can be imported from notebooks/
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config as C
from src import data as D

pd.set_option("display.max_columns", 60)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {0: "#d1495b", 1: "#2e86ab"}            # 0 = false positive, 1 = confirmed
NAMES = {0: "False positive", 1: "Confirmed"}
C.FIG_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(C.SEED)
""")

# ---------------------------------------------------------------- 1. load
md(r"""
## 1. Load the data and record provenance
""")
code(r"""
with open(C.RAW_CSV) as f:
    header = [next(f) for _ in range(2)]
print("Archive file header:", header[1].strip("# \n"))

raw = D.load_raw()
print(f"Raw table: {raw.shape[0]:,} rows x {raw.shape[1]} columns, {raw['kepid'].nunique():,} distinct stars")
raw["koi_disposition"].value_counts()
""")

# ---------------------------------------------------------------- 2. inspect
md(r"""
## 2. Inspect: types, missing values, duplicates, invalid values
""")
code(r"""
print("Column types:", raw.dtypes.astype(str).value_counts().to_dict())
print("Text columns:", list(raw.select_dtypes(exclude="number").columns))
print("Exact duplicate rows:", raw.duplicated().sum())
print("Duplicate KOI names :", raw["kepoi_name"].duplicated().sum())
print("Stars with >1 KOI   :", (raw["kepid"].value_counts() > 1).sum(),
      "(multi-planet systems -> why we split by star)")
""")
code(r"""
miss = raw.isna().mean().mul(100).sort_values(ascending=False)
miss[miss > 0].round(1).to_frame("% missing").head(20)
""")
code(r"""
# Physically impossible values (must be > 0)
(raw[C.POSITIVE_FEATURES] <= 0).sum().to_frame("count <= 0").T
""")
code(r"""
raw[C.FEATURES].describe().T.round(3)
""")
md(r"""
**What this shows**
- Only `koi_disposition` (the target), names and the pipeline name are text. All 12 features are numeric, so **no categorical encoding is needed**.
- There are **no duplicate rows or KOI names**. Many stars host several KOIs, so a random row split would put the same star on both sides. That is why we **split by star**.
- `koi_teq_err1/err2` are 100% empty. About 4-5% of rows lack the transit/star fit values.
- 4 values are physically impossible (a depth, an insolation and two signal-to-noise values equal to 0). These become missing values.
- The ranges are huge (e.g. planet radius up to ~200,000 Earth radii, which is impossible for a planet). Those extreme values are real *signals of fakes* (a star eclipsing a star), so we **keep them**. We tame their scale with a log transform instead of deleting them.
""")

# ---------------------------------------------------------------- 3. leakage
md(r"""
## 3. Remove leakage and non-physical columns

*Leakage* means giving the model information it would not have for a genuinely new dip,
usually because that column was produced by the same vetting process that decided the label.
""")
code(r"""
pd.DataFrame({"reason": C.DROPPED}).rename_axis("dropped column")
""")
code(r"""
# Demonstration: how strongly the leaky columns give the answer away
lab_raw = raw[raw["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
y_raw = (lab_raw["koi_disposition"] == "CONFIRMED").astype(int)
print("koi_pdisposition agrees with label :", f"{((lab_raw['koi_pdisposition']=='CANDIDATE').astype(int) == y_raw).mean():.1%}")
flag_any = lab_raw.filter(like="koi_fpflag").gt(0).any(axis=1)
print("'any fp flag set' agrees with label:", f"{((~flag_any).astype(int) == y_raw).mean():.1%}")
print("has a kepler_name agrees with label:", f"{(lab_raw['kepler_name'].notna().astype(int) == y_raw).mean():.1%}")
""")
md(r"""
These columns would give near-perfect but **meaningless** scores, so they are removed.
""")

# ---------------------------------------------------------------- 4. clean
md(r"""
## 4. Clean

Fixed rules only (no statistics learned from the data, so they are safe to apply before splitting):
1. Drop exact duplicates (none found).
2. Set physically impossible values (<= 0 for positive quantities) to missing.
3. Drop rows missing at least half of the 12 features (no transit/star fit at all).
4. Keep only the 12 features + IDs. Separate CANDIDATE rows out.
""")
code(r"""
labelled, candidates, rep = D.clean(raw)
for k, v in rep.items():
    print(f"{k:28s} {v}")
""")
md(r"""
**Why drop the "no fit" rows instead of filling them in?** Almost all of them are false positives (see the count by class above).
If we filled them in, the model would learn "missing values = fake". That pattern comes from the vetting process, not from physics.
""")

# ---------------------------------------------------------------- 5. split
md(r"""
## 5. Split by star (train 80% / test 20%)

`StratifiedGroupKFold` makes 5 folds where **each star sits in exactly one fold**, with a similar class balance in every fold.
Fold 0 becomes the held-out **test set**, which we do not touch until final evaluation. Model tuning (next stage) uses grouped cross-validation on the training set only.
""")
code(r"""
train, test = D.split_by_star(labelled)
summary = pd.DataFrame({
    "rows":  [len(train), len(test)],
    "stars": [train.kepid.nunique(), test.kepid.nunique()],
    "% confirmed": [train.label.mean()*100, test.label.mean()*100],
}, index=["train", "test"]).round(1)
print("Stars shared between train and test:", len(set(train.kepid) & set(test.kepid)))
summary
""")
code(r"""
C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
train.to_csv(C.PROCESSED_DIR / "train.csv", index=False)
test.to_csv(C.PROCESSED_DIR / "test.csv", index=False)
candidates.to_csv(C.PROCESSED_DIR / "candidates.csv", index=False)
print("Saved train/test/candidates to", C.PROCESSED_DIR.relative_to(C.ROOT))
""")
md(r"""
**Preprocessing plan for modelling (fitted on training data only, inside a scikit-learn `Pipeline`):**

| Step | Why | Learned from data? |
|---|---|---|
| log10 of 8 skewed features | values span many orders of magnitude | no (fixed formula) |
| median imputation | only 2 missing cells remain after cleaning, but the app and new data may have gaps | yes, train medians only |
| standard scaling | LR, KNN and SVM depend on distances / weights | yes, train mean/std only |
| encoding | **not needed**: every feature is numeric | - |
| resampling (SMOTE etc.) | **not needed**: 37/63 imbalance is mild; we use class weights + F1/ROC-AUC instead | - |

Tree models (Random Forest, XGBoost) do not need scaling. It does no harm, though, so keeping one pipeline keeps the comparison fair.
""")

# ---------------------------------------------------------------- 6. EDA
md(r"""
## 6. Exploratory data analysis

All EDA uses the **training set only**, so nothing we learn here peeks at the test set.
""")
code(r"""
tr = train.copy()
tr["class"] = tr["label"].map(NAMES)
trl = D.log_transform(tr[C.FEATURES]).join(tr[["label", "class"]])

desc = tr.groupby("class")[C.FEATURES].median().T
desc["ratio FP/Conf"] = desc["False positive"] / desc["Confirmed"]
desc.round(3)
""")

md("### Plot 1: Class balance (and the unsolved candidates)")
code(r"""
counts = pd.Series({"Confirmed (train)": tr.label.sum(), "False positive (train)": (tr.label == 0).sum(),
                    "Candidate (unsolved, app only)": len(candidates)})
ax = counts.plot.bar(color=[PAL[1], PAL[0], "#999999"], figsize=(7, 4), rot=0)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width()/2, p.get_height()), ha="center", va="bottom")
ax.set_ylabel("KOIs"); ax.set_title("Plot 1 - Class balance")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "01_class_balance.png", dpi=120); plt.show()
""")
md(r"""**Interpretation.** About 37.5% of the training KOIs are confirmed planets and 62.5% are false positives. The imbalance is mild, so we **don't resample**. Instead we use class weights and judge models with F1 and ROC-AUC as well as accuracy. A model that always says "fake" would already get ~62% accuracy, and that is the baseline to beat. The 1,873 candidates are kept aside for the app.""")

md("### Plot 2: Feature distributions by class (log scale where skewed)")
code(r"""
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
for ax, col in zip(axes.flat, C.FEATURES):
    d = trl[trl.koi_impact.le(1.5)] if col == "koi_impact" else trl   # zoom: a few impacts reach ~100
    sns.kdeplot(data=d, x=col, hue="label", palette=PAL, common_norm=False, fill=True, alpha=.35, ax=ax, legend=False)
    ax.set_xlabel(("log10 " if col in C.LOG_FEATURES else "") + col)
fig.legend([plt.Rectangle((0,0),1,1,color=PAL[1]), plt.Rectangle((0,0),1,1,color=PAL[0])],
           ["Confirmed", "False positive"], loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04))
fig.suptitle("Plot 2 - Distribution of each feature by class (impact zoomed to 0-1.5)", y=1.01)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "02_distributions.png", dpi=120, bbox_inches="tight"); plt.show()
""")
md(r"""**Interpretation.**
- **Planet radius, depth and signal-to-noise are bimodal for false positives.** There is a second hump of huge, deep, very strong signals. These are typically two stars eclipsing each other, which block far more light than any planet could.
- **Period:** false positives pile up at very short periods (< ~1 day) and at very long ones (> ~300 days). Confirmed planets peak around 10 days.
- **Temperature and insolation:** false positives skew hotter, because they are closer-in, more irradiated objects.
- **Impact parameter** (zoomed): confirmed planets peak near 0 (crossing the centre of the star). False positives have an extra peak above 1, which means grazing the edge.
- **Star properties** (temperature, gravity, radius, brightness) overlap a lot between classes. They help only a little on their own, but they give context: the same depth means a different planet size around a bigger star.""")

md("### Plot 3: Planet radius vs orbital period")
code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
for lab in [0, 1]:
    s = tr[tr.label == lab]
    ax.scatter(s.koi_period, s.koi_prad, s=6, alpha=.4, color=PAL[lab], label=NAMES[lab])
ax.set_xscale("log"); ax.set_yscale("log")
ax.axhline(1, color="green", ls=":", lw=1); ax.text(0.3, 1.1, "Earth", color="green")
ax.axhline(11.2, color="orange", ls=":", lw=1); ax.text(0.3, 12.5, "Jupiter", color="orange")
ax.axhline(22, color="k", ls="--", lw=1); ax.text(0.3, 25, "~2 Jupiter radii: too big for a planet", color="k")
ax.set_xlabel("Orbital period [days, log]"); ax.set_ylabel("Planet radius [Earth radii, log]")
ax.set_title("Plot 3 - Size vs orbit"); ax.legend(markerscale=3)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "03_radius_vs_period.png", dpi=120); plt.show()
print("Share of radius > 22 Earth radii that are false positives:",
      f"{(tr[tr.koi_prad > 22].label == 0).mean():.1%}  (n={int((tr.koi_prad > 22).sum())})")
""")
md(r"""**Interpretation.** This is the clearest single pattern in the data. Above roughly 2 Jupiter radii (~22 Earth radii), almost every object is a false positive (99.1% of 1,544 training rows). Nothing that big can be a planet; it is usually a small star. Below that line, the two classes overlap heavily, so size alone cannot decide, and the model must combine features.""")

md("### Plot 4: Confirmed rate by planet size and by impact parameter")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
rbins = [0, 1.25, 2, 4, 6, 10, 15, 22, 50, np.inf]
r = tr.groupby(pd.cut(tr.koi_prad, rbins), observed=True).label.agg(["mean", "size"])
axes[0].bar(r.index.astype(str), r["mean"] * 100, color=PAL[1])
for i, (m, n) in enumerate(zip(r["mean"], r["size"])):
    axes[0].text(i, m * 100 + 1, f"n={n}", ha="center", fontsize=8)
axes[0].set_xlabel("Planet radius bin [Earth radii]"); axes[0].set_ylabel("% confirmed"); axes[0].tick_params(axis="x", rotation=30)
axes[0].set_title("Confirmed rate by size")

ibins = [0, .2, .4, .6, .8, .9, 1.0, 1.2, np.inf]
b = tr.groupby(pd.cut(tr.koi_impact, ibins, include_lowest=True), observed=True).label.agg(["mean", "size"])
axes[1].bar(b.index.astype(str), b["mean"] * 100, color=PAL[1])
for i, (m, n) in enumerate(zip(b["mean"], b["size"])):
    axes[1].text(i, m * 100 + 1, f"n={n}", ha="center", fontsize=8)
axes[1].set_xlabel("Impact parameter bin (0 = centre of star, >1 = grazing)"); axes[1].tick_params(axis="x", rotation=30)
axes[1].set_title("Confirmed rate by impact parameter")
fig.suptitle("Plot 4 - How the chance of being a real planet changes", y=1.02)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "04_confirmed_rate.png", dpi=120, bbox_inches="tight"); plt.show()
""")
md(r"""**Interpretation.**
- **Size:** the confirmed rate peaks at **2-4 Earth radii** (~69%, the common "sub-Neptunes"). It falls sharply above 15 Earth radii (≤ 4%). The smallest bin (< 1.25) is also lower (~31%), probably because tiny dips are hard to verify, not because small planets are rare.
- **Impact parameter:** when the impact parameter is above 1 (the object only grazes the edge of the star), the confirmed rate drops to ~1-2%. Grazing geometry is typical of eclipsing binaries. Between 0 and 1 the rate is not a simple trend, so the model needs to learn a threshold-like rule. Tree models are good at that.

*(percentages read from the bars, so they are rounded)*""")

md("### Plot 5: Correlation between features (log space, training set)")
code(r"""
corr = trl[C.FEATURES + ["label"]].corr(method="spearman")
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .7}, annot_kws={"size": 7})
plt.title("Plot 5 - Spearman correlation (incl. label)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "05_correlation.png", dpi=120); plt.show()
corr["label"].drop("label").sort_values().round(3).to_frame("Spearman with label")
""")
md(r"""**Interpretation.**
- **Redundant pairs:** `koi_teq` and `koi_insol` have rank correlation 1.00, because both come from the same star and orbit values (insolation ∝ T_eq⁴). `koi_slogg` and `koi_srad` have −0.98 (bigger stars have lower surface gravity). `koi_period` and `koi_teq` have −0.89 (closer orbits are hotter). We **keep all of them**. Trees don't mind, and regularisation in Logistic Regression handles it. Their *individual* importance will be shared between the pair, which matters when reading SHAP later.
- **Correlation with the label** is weak for every single feature (the strongest is planet radius at −0.29). The signal is **non-linear and combined** (see Plots 3-4), which suggests non-linear models (Random Forest, XGBoost, SVM with an RBF kernel) should beat Logistic Regression.""")

md("### Plot 6: Signal strength vs transit depth")
code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
for lab in [0, 1]:
    s = tr[tr.label == lab]
    ax.scatter(s.koi_depth, s.koi_model_snr, s=6, alpha=.4, color=PAL[lab], label=NAMES[lab])
ax.set_xscale("log"); ax.set_yscale("log")
ax.axvline(1e4, color="k", ls="--", lw=1); ax.text(1.2e4, 3, "depth > 1% of starlight", fontsize=9)
ax.set_xlabel("Transit depth [ppm, log]"); ax.set_ylabel("Signal-to-noise [log]")
ax.set_title("Plot 6 - Depth vs signal-to-noise"); ax.legend(markerscale=3)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "06_depth_vs_snr.png", dpi=120); plt.show()
print("Share of depth > 10,000 ppm that are false positives:",
      f"{(tr[tr.koi_depth > 1e4].label == 0).mean():.1%}  (n={int((tr.koi_depth > 1e4).sum())})")
""")
md(r"""**Interpretation.** Transits deeper than 1% of the starlight (10,000 ppm) are 96.1% false positives (1,092 training rows). A Jupiter-sized planet in front of a Sun-like star blocks only ~1%, so deeper dips usually come from a star. Very high signal-to-noise is also suspicious for the same reason. The signal is strong because the dip is huge, not because the measurement is better.""")

md("### Plot 7: Where the unsolved candidates sit")
code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
for lab in [0, 1]:
    s = tr[tr.label == lab]
    ax.scatter(s.koi_period, s.koi_prad, s=5, alpha=.25, color=PAL[lab], label=NAMES[lab])
ax.scatter(candidates.koi_period, candidates.koi_prad, s=6, alpha=.6, color="#f0a202", label="Candidate (unsolved)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Orbital period [days, log]"); ax.set_ylabel("Planet radius [Earth radii, log]")
ax.set_title("Plot 7 - Candidates vs solved cases"); ax.legend(markerscale=3)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "07_candidates.png", dpi=120); plt.show()
pd.DataFrame({"candidates": candidates[C.FEATURES].median(), "train confirmed": tr[tr.label==1][C.FEATURES].median(),
              "train false pos.": tr[tr.label==0][C.FEATURES].median()}).round(2)
""")
md(r"""**Interpretation.** The unsolved candidates sit mostly in the **small-planet, longer-period region**. Their median radius is 1.74 Earth radii and their median signal-to-noise is 11, much weaker than either solved class (28.5 and 34.5). That makes sense: they are the hardest, weakest signals, which is *why* they remain unsolved. It also warns us that predictions on candidates will often be **less certain** than on the test set. This motivates the reliability feature (unusual-input detection and the "unsure" zone) in Stage 4.""")

md(r"""
## Stage 1 summary
- **Data:** 9,564 KOIs (downloaded 12 Dec 2026). After cleaning, **7,328 usable labelled rows** (2,746 confirmed, 4,582 false positive) from 6,424 stars. That is well above the 1,000-row minimum, with no augmentation. 1,873 candidates are kept for the app.
- **Cleaning:** no duplicates. 4 impossible values became missing. 363 "no-fit" rows were dropped (most of them false positives, so keeping them would leak). 15+ leaky or non-physical columns were removed.
- **Split:** 5,861 train rows and 1,467 test rows, with **zero stars shared**. The class balance is the same in both (37.5% confirmed).
- **EDA findings:** giant size, deep dips, grazing impact (>1) and very short or very long periods all point to *fake*. The patterns are non-linear and combined.
- **Next (Stage 2):** a pipeline (log → impute → scale) plus five models, tuned with grouped cross-validation on the training set only, then evaluated once on the test set.
""")

# ================================================================ STAGE 2
md(r"""
# Stage 2: Models, tuning and evaluation

**Plan**
1. Same inputs for every model: the 12 features. Same pipeline: log10 → median imputation → standard scaling → model.
2. **Tuning on the training set only**, with **grouped 5-fold cross-validation** (each star stays in one fold), scored by **ROC-AUC**.
   ROC-AUC measures how well the model *ranks* planets above fakes, independent of any threshold.
3. The **test set is used once**, at the end, to compare the five tuned models.
""")
code(r"""
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.metrics import roc_curve
from src import models as M

X_tr, y_tr, g_tr = train[C.FEATURES], train[C.TARGET], train[C.GROUP]
X_te, y_te = test[C.FEATURES], test[C.TARGET]

# Baseline: always predict the majority class ("false positive")
print(f"Majority-class baseline accuracy on test: {(y_te == 0).mean():.3f}  (F1 = 0, ROC-AUC = 0.5)")
""")

md(r"""
## 7. Hyperparameter tuning (grouped 5-fold CV on training data)

- **Logistic Regression, KNN:** small grids, so we try every combination (`GridSearchCV`).
- **SVM, Random Forest, XGBoost:** larger spaces, so we try 30 random combinations each (`RandomizedSearchCV`, fixed seed).
- `class_weight="balanced"` is one of the options. It lets the search decide whether to give the rarer "confirmed" class extra weight.
""")
code(r"""
specs = M.model_specs()
searches, rows = {}, []
for name, spec in specs.items():
    s = M.tune(name, spec, X_tr, y_tr, g_tr)
    searches[name] = s
    r = s.cv_results_; i = s.best_index_
    rows.append({"model": name,
                 "CV ROC-AUC": r["mean_test_roc_auc"][i], "± std": r["std_test_roc_auc"][i],
                 "CV F1": r["mean_test_f1"][i], "CV accuracy": r["mean_test_accuracy"][i],
                 "train ROC-AUC": r["mean_train_roc_auc"][i],
                 "configs tried": len(r["params"]), "time (s)": s.elapsed_})
    pd.DataFrame(r).to_csv(C.ROOT / "reports" / f"cv_results_{M.slug(name)}.csv", index=False)
    print(f"{name:20s} best: { {k.replace('model__',''): v for k, v in s.best_params_.items()} }")
cv_table = pd.DataFrame(rows).set_index("model").round(3)
cv_table
""")
md(r"""**Interpretation (cross-validation, training data only).**
- **SVM, XGBoost and Random Forest are close at the top**, with CV ROC-AUC around 0.97-0.98. KNN follows at 0.961. **Logistic Regression lags far behind (0.858)**, as the weak single-feature correlations in EDA suggested. A straight-line boundary can't capture rules like "fake if bigger than ~22 Earth radii *or* grazing".
- The fold-to-fold spread (± std) is small (≤ 0.01), so the ranking is stable across different groups of stars.
- **Train vs CV score:** Random Forest, XGBoost and KNN reach 1.000 on the training folds. They memorise the training rows: KNN with distance weights puts each training point at distance 0 from itself, and trees grow very deep. What matters is the *CV* score on unseen stars, which stays high. That means they generalise despite memorising. Logistic Regression has train ≈ CV, which means it is *under*fitting, not overfitting.
- **Search-boundary note:** some best values sit at the edge of their grid (LR C = 100, SVM C = 30, XGBoost depth = 7). A wider grid *might* add a tiny gain. The config table below shows that nearby settings change CV AUC by only ~0.002-0.006, so the expected gain is small.""")

md(r"""
## 8. Model settings for the app (real pre-trained configurations)

The app lets the user change one main setting per model. To make that **genuine**, each option is a
separately trained pipeline. We take the tuned model, change only that one setting, and score it with the same grouped CV.
""")
code(r"""
registry = {"features": C.FEATURES, "models": {}}
cfg_rows = []
for name, spec in specs.items():
    best = searches[name].best_params_
    variants = {"Tuned (best CV)": best}
    for v in spec["knob_values"]:
        if v != best[spec["knob"]]:
            variants[f"{spec['knob_label']} = {v}"] = {**best, spec["knob"]: v}
    registry["models"][name] = {"knob": spec["knob_label"], "configs": {}}
    for cfg_name, params in variants.items():
        pipe = clone(searches[name].best_estimator_).set_params(**params)
        cv = cross_validate(pipe, X_tr, y_tr, groups=g_tr, cv=M.grouped_cv(), scoring="roc_auc", n_jobs=-1)
        M.finalize(pipe.named_steps["model"])
        pipe.fit(X_tr, y_tr)
        fname = M.save_model(pipe, name, cfg_name)
        registry["models"][name]["configs"][cfg_name] = {
            "file": fname, "params": {k.replace("model__", ""): v for k, v in params.items()},
            "cv_roc_auc": float(cv["test_score"].mean())}
        cfg_rows.append({"model": name, "config": cfg_name, "CV ROC-AUC": cv["test_score"].mean()})
pd.DataFrame(cfg_rows).set_index(["model", "config"]).round(3)
""")
md(r"""**Interpretation.** These 15 pipelines are what the app's "model settings" control selects. No retraining happens in the app, and every option is a real trained model. The effect of each setting is visible and sensible. A very strong penalty (LR C = 0.01) or shallow trees (RF depth 6) underfit and lose ~0.01-0.04 AUC. Very small k in KNN (k = 5) is noisier. The tuned setting is the best or tied-best in every case, which is expected because it was chosen by this same CV.""")

md(r"""
## 9. Final evaluation on the held-out test set (used once)

Default decision threshold = 0.5. The model says "planet" when P(planet) ≥ 0.5.
""")
code(r"""
final = {name: M.load_model(registry["models"][name]["configs"]["Tuned (best CV)"]["file"]) for name in specs}
probas = {name: p.predict_proba(X_te)[:, 1] for name, p in final.items()}

test_rows = []
for name, pr in probas.items():
    m = M.metrics(y_te, pr)
    lo, hi = M.bootstrap_ci(y_te, pr, "f1")
    alo, ahi = M.bootstrap_ci(y_te, pr, "roc_auc")
    test_rows.append({"model": name, **m, "F1 95% CI": f"{lo:.3f}-{hi:.3f}", "AUC 95% CI": f"{alo:.3f}-{ahi:.3f}"})
    registry["models"][name]["test"] = m
test_table = pd.DataFrame(test_rows).set_index("model")
test_table.to_csv(C.ROOT / "reports" / "test_comparison.csv")
test_table.round(3).sort_values("roc_auc", ascending=False)
""")
code(r"""
metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
ax = test_table[metric_cols].plot.bar(figsize=(12, 5), rot=0, width=.8, colormap="viridis")
ax.set_ylim(0.5, 1); ax.set_ylabel("score on test set"); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, 1.13))
ax.axhline((y_te == 0).mean(), color="grey", ls=":", lw=1); ax.text(-.45, (y_te == 0).mean() + .005, "majority baseline accuracy", fontsize=8, color="grey")
plt.title("Plot 8 - Test-set comparison of the five tuned models", pad=35)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "08_model_comparison.png", dpi=120); plt.show()
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for name, pr in probas.items():
    fpr, tpr, _ = roc_curve(y_te, pr)
    axes[0].plot(fpr, tpr, label=f"{name} (AUC {M.metrics(y_te, pr)['roc_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate (recall)")
axes[0].set_title("ROC curves"); axes[0].legend(fontsize=9)
for name, pr in probas.items():
    axes[1].hist(pr, bins=40, histtype="step", lw=1.5, label=name)
axes[1].set_xlabel("Predicted P(planet)"); axes[1].set_ylabel("test KOIs"); axes[1].set_title("How confident is each model?"); axes[1].legend(fontsize=9)
fig.suptitle("Plot 9 - ROC curves and predicted-probability distributions (test set)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "09_roc_and_probas.png", dpi=120); plt.show()
""")
code(r"""
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (name, pr) in zip(axes, probas.items()):
    cm = M.conf_matrix(y_te, pr)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["pred FP", "pred planet"], yticklabels=["true FP", "true planet"])
    ax.set_title(name)
fig.suptitle("Plot 10 - Confusion matrices on the test set (threshold 0.5)", y=1.04)
plt.tight_layout(); plt.savefig(C.FIG_DIR / "10_confusion_matrices.png", dpi=120, bbox_inches="tight"); plt.show()
""")
md(r"""**Interpretation (test set: 1,467 KOIs from stars never seen in training).**
- The test scores **match the CV scores closely** (e.g. XGBoost: CV AUC 0.977, test AUC 0.981). That means the tuning didn't overfit the validation folds, and the grouped split worked.
- **XGBoost has the best accuracy (0.934), precision (0.899), F1 (0.913) and ROC-AUC (0.981).** SVM and Random Forest are within ~0.01 and their 95% intervals overlap. **KNN has the highest recall (0.942)**, catching the most planets, but it raises more false alarms (90). Every non-linear model is far above the 0.625 majority baseline. Logistic Regression is clearly weaker (F1 0.712).
- **Confusion matrices (XGBoost):** of 550 real planets, 510 are found and 40 are missed. Of 917 fakes, 57 are wrongly called planets. Errors are fairly balanced between the two kinds.
- **Probability histogram:** the non-linear models push most KOIs to near 0 or near 1 (very confident). Logistic Regression spreads its predictions across the middle. Confident is not the same as *calibrated*, though. We test whether "0.9" really means 90% in Stage 4 (reliability).""")

md(r"""
## 10. Choosing the final model
""")
code(r"""
# Selection is based on CROSS-VALIDATION (training data), not the test set.
best_by_cv = cv_table["CV ROC-AUC"].idxmax()
print("Highest CV ROC-AUC:", best_by_cv)
# Is the gap to the runner-up meaningful? Paired bootstrap of the test AUC difference.
order = cv_table["CV ROC-AUC"].sort_values(ascending=False).index
a, b = order[0], order[1]
rng = np.random.default_rng(C.SEED); diffs = []
yv = y_te.to_numpy()
for _ in range(1000):
    i = rng.integers(0, len(yv), len(yv))
    diffs.append(M.metrics(yv[i], probas[a][i])["roc_auc"] - M.metrics(yv[i], probas[b][i])["roc_auc"])
print(f"Test AUC difference {a} - {b}: {np.mean(diffs):+.4f}, 95% CI {np.percentile(diffs, 2.5):+.4f} to {np.percentile(diffs, 97.5):+.4f}")
""")
md(r"""**Final model: XGBoost (tuned).** Justification:
1. **Highest CV ROC-AUC (0.977)**, which is the selection rule we fixed *before* looking at the test set. It also tops every test metric except recall.
2. **Honest caveat:** its test AUC lead over SVM is small (+0.003), and the 95% bootstrap interval includes 0. On ranking ability alone, the two are statistically tied.
3. Among the tied models, XGBoost wins on **practical** grounds:
   - It explains its predictions **fast and exactly**, using SHAP's TreeExplainer (Stage 4). SVM would need slow, approximate KernelSHAP.
   - It predicts instantly in the app. The SVM needs Platt scaling for probabilities.
   - Its trees can represent threshold rules like "radius > 22 → fake", which match the physics seen in EDA.

The other four models stay available in the app's model selector for comparison.""")
code(r"""
FINAL_MODEL = best_by_cv
registry["final_model"] = FINAL_MODEL
registry["seed"] = C.SEED
registry["train_rows"], registry["test_rows"] = len(train), len(test)
M.save_registry(registry)
print("Saved", len([f for f in C.MODEL_DIR.glob("*.joblib") if f.name != "reliability.joblib"]), "pipelines + registry.json to", C.MODEL_DIR.relative_to(C.ROOT))
""")

# ================================================================ STAGE 4
md(r"""
# Stage 4: Advanced features

Two research-based features, each **integrated in the app** and **evaluated with evidence**:

| # | Feature | Question it answers | Main sources |
|---|---|---|---|
| 1 | **SHAP explanations** | *Why* did the model call this KOI a planet or a fake? | Lundberg & Lee (2017); Lundberg et al. (2020) |
| 2 | **Reliability warnings** | *Can we trust* this particular answer? | Niculescu-Mizil & Caruana (2005); Guo et al. (2017); Geifman & El-Yaniv (2017); Sun et al. (2022) |

Everything is fitted on the **training set only**. The test set is used only to measure the results.
""")
code(r"""
import shap, joblib
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from src import explain as E
from src import reliability as R

final_pipe = final[FINAL_MODEL]
LABELS = {f: f.replace("koi_", "") for f in C.FEATURES}
""")

# ---------------------------------------------------------------- 11 SHAP
md(r"""
## 11. Feature 1: SHAP explanations

**Idea (plain language).** Think of the prediction as a team score. SHAP asks how much each player (feature) added
or removed, compared with an "average" KOI. It averages over every order in which the features could join the team, which makes the split fair.
That idea comes from game theory and is called the *Shapley value*.

**Key property (additivity):** `base value + sum of the 12 contributions = the model's output for this KOI`.
For XGBoost the output is in **log-odds**, so P = 1 / (1 + e^(−log-odds)).

**Method.** XGBoost is a tree model, so we use **TreeExplainer**, which computes the exact values quickly.
For the other models the app uses the slower, approximate **PermutationExplainer**.

We evaluate four things:
1. **Correctness:** does additivity hold?
2. **Global sense:** do the important features match the physics we saw in EDA, and do they agree with an independent method (permutation importance)?
3. **Faithfulness (usefulness):** if we remove the features SHAP calls most important, does the prediction really change more than when we remove random ones?
4. **Stability:** do explanations stay the same when the training seed changes, or when inputs move by a tiny amount?
""")
code(r"""
explainer = E.Explainer(final_pipe, train)
sv_test, base = explainer.explain(X_te)
logit = lambda p: np.log(p / (1 - p))
p_te = final_pipe.predict_proba(X_te)[:, 1]
print("Explainer:", explainer.method, "| units:", explainer.units)
print(f"Base value: {base[0]:.3f} log-odds = P {1/(1+np.exp(-base[0])):.3f} (the average training prediction)")
print(f"Additivity check, max |base + sum(SHAP) - model log-odds| over {len(X_te)} test KOIs: "
      f"{np.abs(base + sv_test.sum(1) - logit(np.clip(p_te, 1e-7, 1-1e-7))).max():.1e}")
""")

md("### 11.1 Global view: which features matter most?")
code(r"""
shap_exp = shap.Explanation(sv_test, base_values=base, data=X_te.to_numpy(), feature_names=[LABELS[f] for f in C.FEATURES])
plt.figure()
shap.plots.beeswarm(shap_exp, max_display=12, show=False)
plt.title("Plot 11 - SHAP summary (test set): each dot is one KOI")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "11_shap_beeswarm.png", dpi=120, bbox_inches="tight"); plt.show()
""")
code(r"""
mean_abs = pd.Series(np.abs(sv_test).mean(0), index=C.FEATURES)
perm = permutation_importance(final_pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=C.SEED, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=C.FEATURES)
glob = pd.DataFrame({"mean |SHAP|": mean_abs, "SHAP rank": mean_abs.rank(ascending=False).astype(int),
                     "permutation AUC drop": perm_s, "perm. rank": perm_s.rank(ascending=False).astype(int)}).sort_values("SHAP rank")
rho = spearmanr(mean_abs, perm_s)[0]
print(f"Spearman agreement between SHAP and permutation importance rankings: {rho:.2f}")
glob.round(4)
""")
md(r"""**Interpretation.**
- **Correctness:** additivity holds to about 0.00003 log-odds, which is rounding error. The explanation accounts for the whole prediction.
- **Planet radius is the most important feature,** followed by signal-to-noise and orbital period. Depth, duration and impact come next. That matches EDA: size, depth and grazing geometry separate fakes from planets. Star brightness, surface gravity and insolation matter least.
- **Independent check:** permutation importance measures how much the test AUC drops when one feature is shuffled. It ranks the features almost the same way (Spearman 0.92), and its top 2 are identical. Two different methods agreeing is evidence the global explanation is real, not an artefact of SHAP.
- **Beeswarm reading:** high radius values (red dots) sit far to the left, pushing strongly towards "fake". Moderate signal-to-noise pushes towards "planet", while very high signal-to-noise pushes towards "fake" (it comes from huge eclipses).
- *Note:* `teq` and `insol` carry the same information (correlation 1.00 in EDA), so they share credit. That is why `insol` ranks low.""")

md("### 11.2 Local view: explaining single KOIs")
code(r"""
def waterfall(kepoi, title, fname):
    i = test.index[test.kepoi_name == kepoi][0]
    e = shap.Explanation(sv_test[i], base_values=base[i], data=X_te.iloc[i].to_numpy(),
                         feature_names=[LABELS[f] for f in C.FEATURES])
    plt.figure()
    shap.plots.waterfall(e, max_display=8, show=False)
    plt.title(f"{title}: P(planet) = {p_te[i]:.3f}")
    plt.tight_layout(); plt.savefig(C.FIG_DIR / fname, dpi=120, bbox_inches="tight"); plt.show()

waterfall("K00087.01", "Plot 12a - Kepler-22 b (confirmed planet)", "12a_waterfall_kepler22b.png")
waterfall("K03800.01", "Plot 12b - K03800.01 (false positive)", "12b_waterfall_k03800.png")
""")
md(r"""**How to read a waterfall.** Start at the bottom value E[f(X)] = −0.541 (the average KOI, P ≈ 0.37). Each bar adds or subtracts log-odds. The top is the model's output f(x).
- **Kepler-22 b** ends at +1.652 log-odds, so P = 1/(1+e^−1.652) ≈ 0.84 (rounded). Its healthy signal-to-noise (57) and planet-like radius (2.3 Earth radii) push towards "planet". Its long period (290 days) and long transit pull the other way, because few long-period signals were confirmed in training. The verdict is "planet", but it isn't fully certain.
- **K03800.01** ends at −6.98 log-odds, so P ≈ 0.001. Its absurd "radius" (26,000 Earth radii, which is a star), its 13% depth and its impact parameter of 25 all push hard towards "fake". The explanation reads like an astronomer's reasoning.""")

md(r"""
### 11.3 Do explanations match physics? (dependence plots)
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, f, logx in zip(axes, ["koi_prad", "koi_impact", "koi_period"], [True, False, True]):
    j = C.FEATURES.index(f)
    ax.scatter(X_te[f], sv_test[:, j], s=6, alpha=.5, c=np.where(y_te == 1, "#2e86ab", "#d1495b"))
    ax.axhline(0, color="k", lw=.8)
    if logx: ax.set_xscale("log")
    if f == "koi_impact": ax.set_xlim(0, 1.6)
    ax.set_xlabel(f); ax.set_ylabel(f"SHAP for {f} (log-odds)")
axes[0].axvline(22, ls="--", color="grey"); axes[1].axvline(1, ls="--", color="grey")
fig.suptitle("Plot 13 - How SHAP contribution changes with the feature value (blue = confirmed, red = false positive)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "13_shap_dependence.png", dpi=120, bbox_inches="tight"); plt.show()
""")
md(r"""**Interpretation.** The model learned the physics we found in EDA, and SHAP lets us *see* it:
- **Radius:** a positive contribution between ~1 and ~10 Earth radii, then a steep drop to −2 to −4 above ~20 (dashed line ≈ 2 Jupiter radii).
- **Impact parameter:** a sharp cliff at **1.0** (dashed line). Grazing transits are pushed towards "fake".
- **Period:** very short periods (< ~2 days) and very long ones (> ~300 days) push towards "fake", and 10-100 days pushes towards "planet". Very long periods are hard to confirm with only a few transits.""")

md(r"""
### 11.4 Faithfulness test: are the "important" features really important?

For 400 test KOIs, we **replace k features with the training median** (a "neutral" value) and measure how much P(planet) changes.
If SHAP is faithful, replacing the **top-k SHAP features** should change the prediction much more than replacing **k random** features
or the **k least important** ones. This is the "deletion" test used in explanation research.
""")
code(r"""
rng = np.random.default_rng(C.SEED)
idx = rng.choice(len(X_te), 400, replace=False)
Xs, Ss, ps = X_te.iloc[idx].reset_index(drop=True), sv_test[idx], p_te[idx]
med = X_tr.median()

def deletion(order_fn, k):
    X2 = Xs.copy()
    for r in range(len(X2)):
        for j in order_fn(r)[:k]:
            X2.iat[r, j] = med.iloc[j]
    p2 = final_pipe.predict_proba(X2)[:, 1]
    return np.abs(p2 - ps).mean(), ((p2 >= .5) != (ps >= .5)).mean()

rows = []
for k in [1, 3]:
    for name, fn in [("top-k by SHAP", lambda r: np.argsort(-np.abs(Ss[r]))),
                     ("random k", lambda r: rng.permutation(12)),
                     ("bottom-k by SHAP", lambda r: np.argsort(np.abs(Ss[r])))]:
        d, flip = deletion(fn, k)
        rows.append({"k": k, "features replaced": name, "mean |change in P|": d, "verdicts flipped": flip})
faith = pd.DataFrame(rows).set_index(["k", "features replaced"])
faith.round(3)
""")
md(r"""**Interpretation (usefulness).** Replacing just the **single** feature SHAP ranks highest changes P(planet) by 0.18 on average and flips 16% of verdicts. Replacing a random feature changes it by only 0.04 (4% flips), and replacing the least important one by 0.01. With 3 features the gap is similar: 0.43 versus 0.12 versus 0.03. That is roughly **4-5× the effect of random features**, so the features SHAP highlights really are the ones driving each prediction. The explanations are *faithful*, not decorative.
*(Numbers rounded; based on 400 randomly chosen test KOIs.)*""")

md(r"""
### 11.5 Stability test

An explanation is only useful if it doesn't change randomly. We test three kinds of stability on the test set:
- **Seed stability:** retrain XGBoost with 5 different random seeds (same settings, same data) and compare each KOI's explanation with the original.
- **Input-noise stability:** nudge every input by a tiny random amount (about 1%, well below the typical measurement errors in the catalogue) and recompute.
- **Model stability:** compare the global feature ranking of XGBoost with that of Random Forest, a different tree model.

Measures: **top-3 agreement** (share of the 3 most important features that match) and **rank correlation** (Spearman, 1 = same order).
""")
code(r"""
stab = []
for s in [1, 7, 21, 99, 2024]:
    p2 = clone(final_pipe); p2.set_params(model__random_state=s); p2.fit(X_tr, y_tr)
    v2, _ = E.Explainer(p2, train).explain(X_te)
    stab.append({"test": f"retrained, seed {s}", "top-3 agreement": E.topk_agreement(sv_test, v2),
                 "rank corr.": E.rowwise_spearman(sv_test, v2)})
noise_rng = np.random.default_rng(C.SEED)
for rep in range(3):
    Xn = X_te * (1 + noise_rng.normal(0, 0.01, X_te.shape))
    Xn["koi_impact"] = X_te["koi_impact"] + noise_rng.normal(0, 0.01, len(X_te))   # impact can be 0: additive noise
    vn, _ = explainer.explain(Xn)
    stab.append({"test": f"inputs +-1% noise, repeat {rep+1}", "top-3 agreement": E.topk_agreement(sv_test, vn),
                 "rank corr.": E.rowwise_spearman(sv_test, vn)})
stab = pd.DataFrame(stab).set_index("test")
rf_exp = E.Explainer(final["Random Forest"], train)
rf_vals, _ = rf_exp.explain(X_te)
rf_rank = spearmanr(np.abs(sv_test).mean(0), np.abs(rf_vals).mean(0))[0]
print(f"Global ranking agreement XGBoost vs Random Forest (Spearman): {rf_rank:.2f}")
print(f"Mean seed stability: top-3 {stab.iloc[:5, 0].mean():.3f}, rank corr. {stab.iloc[:5, 1].mean():.3f}")
print(f"Mean noise stability: top-3 {stab.iloc[5:, 0].mean():.3f}, rank corr. {stab.iloc[5:, 1].mean():.3f}")
stab.round(3)
""")
md(r"""**Interpretation (stability).**
- **Seed stability:** retraining with 5 different seeds keeps on average **93% of each KOI's top-3 features** (rank correlation 0.94). The explanation is a property of the data, not of one random training run.
- **Noise stability:** ±1% nudges to the inputs keep **95%** of the top-3 features. Small measurement changes don't scramble the explanation.
- **Model stability:** Random Forest, a different algorithm, ranks the features globally in a very similar order (Spearman 0.87).
- **Limitation:** stability is high but not perfect. Where two features are almost tied (e.g. depth and duration), they can swap places. The app therefore shows the *values* of the contributions, not only the order.""")

# ---------------------------------------------------------------- 12 reliability
md(r"""
## 12. Feature 2: Reliability warnings

A single "93% accurate" figure hides the fact that some answers are much safer than others. This feature gives every prediction a **reliability status**:

| Status | Rule | Meaning |
|---|---|---|
| ✅ **confident** | calibrated P is far from 0.5 | trust the verdict |
| ⚠️ **unsure** | calibrated P between 1−τ and τ | coin-flip zone: needs a human / follow-up |
| 🛸 **unusual input** | input far from all training KOIs | the model is extrapolating |

Three steps, all **fitted on training data only**:
1. **Calibration:** isotonic regression on *out-of-fold* predictions (grouped 5-fold CV), so "0.8" really means ~80%.
2. **Unsure zone:** τ = the smallest confidence cut-off at which confident out-of-fold cases reach **97% accuracy** (Chow's reject option / selective classification).
3. **Unusual inputs:** distance to the 10th-nearest training KOI in the model's scaled feature space. Flag it if the distance is above the 99th percentile seen in training (k-NN out-of-distribution detection).
""")
md("### 12.1 Calibration: does 0.8 really mean 80%?")
code(r"""
# Out-of-fold predictions + isotonic calibrator + tau for EVERY saved configuration (the app can use any of them)
rel = {}
oof_store = {}
for name, info in registry["models"].items():
    for cfg_name, cfg in info["configs"].items():
        pipe = M.load_model(cfg["file"])
        oof = R.oof_proba(pipe, X_tr, y_tr, g_tr)
        iso = R.fit_calibrator(oof, y_tr)
        tau = R.choose_tau(iso.predict(oof), y_tr)
        rel[cfg["file"]] = {"calibrator": iso, "tau": tau}
        if cfg_name == "Tuned (best CV)":
            oof_store[name] = oof

cal_rows = []
for name in specs:
    iso = rel[registry["models"][name]["configs"]["Tuned (best CV)"]["file"]]["calibrator"]
    raw, cal = probas[name], iso.predict(probas[name])
    cal_rows.append({"model": name, "ECE raw": R.ece(raw, y_te), "ECE calibrated": R.ece(cal, y_te),
                     "Brier raw": R.brier(raw, y_te), "Brier calibrated": R.brier(cal, y_te),
                     "accuracy raw": ((raw >= .5) == y_te).mean(), "accuracy calibrated": ((cal >= .5) == y_te).mean()})
cal_table = pd.DataFrame(cal_rows).set_index("model")
cal_table.round(4)
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, use_cal in zip(axes, [False, True]):
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect")
    for name in specs:
        pr = probas[name]
        if use_cal:
            pr = rel[registry["models"][name]["configs"]["Tuned (best CV)"]["file"]]["calibrator"].predict(pr)
        rc = R.reliability_curve(pr, y_te)
        ax.plot(rc["mean predicted"], rc["fraction planets"], "o-", ms=4, label=name)
    ax.set_xlabel("predicted P(planet)"); ax.set_title("after isotonic calibration" if use_cal else "raw model output")
axes[0].set_ylabel("actual fraction of planets"); axes[1].legend(fontsize=9)
fig.suptitle("Plot 14 - Reliability diagrams on the test set (closer to the diagonal = better calibrated)")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "14_reliability_diagrams.png", dpi=120, bbox_inches="tight"); plt.show()
""")
md(r"""**Interpretation.**
- **ECE** (expected calibration error) is the average gap between predicted probability and actual frequency. 0 is perfect. For example, if the KOIs given ~0.4 are actually 60% planets, that bin has a gap of 0.2.
- Calibration **clearly helps KNN (ECE 0.041 → 0.022), Random Forest (0.030 → 0.017) and Logistic Regression (0.025 → 0.014)**. Those models' raw outputs are vote shares or squashed scores, not true probabilities.
- **XGBoost (0.017 → 0.017) and SVM (0.015 → 0.015) were already well calibrated** (log-loss training and Platt scaling respectively). For them the calibrator changes almost nothing. It does no harm: accuracy and Brier score stay essentially the same.
- So calibration is worth applying for some models and harmless for the rest. The app uses calibrated probabilities for every model, which makes the "unsure zone" mean the same thing whichever model is selected.
- *Caveat:* the middle bins contain few KOIs (most predictions are near 0 or 1), so the curves wobble there.""")

md("### 12.2 Unsure zone: accuracy on confident vs flagged cases")
code(r"""
fin_file = registry["models"][FINAL_MODEL]["configs"]["Tuned (best CV)"]["file"]
iso, tau = rel[fin_file]["calibrator"], rel[fin_file]["tau"]
p_cal = iso.predict(p_te)
pred = (p_cal >= .5).astype(int)
unsure = R.is_unsure(p_cal, tau)
print(f"tau = {tau}: 'unsure' if calibrated P(planet) is between {1-tau:.2f} and {tau:.2f} (chosen on training out-of-fold predictions)")
pd.DataFrame({
    "test KOIs": [len(y_te), (~unsure).sum(), unsure.sum()],
    "share": [1, (~unsure).mean(), unsure.mean()],
    "accuracy": [(pred == y_te).mean(), (pred[~unsure] == y_te[~unsure]).mean(), (pred[unsure] == y_te[unsure]).mean()],
    "errors": [(pred != y_te).sum(), (pred[~unsure] != y_te[~unsure]).sum(), (pred[unsure] != y_te[unsure]).sum()],
}, index=["all", "confident", "unsure (flagged)"]).round(3)
""")
code(r"""
conf = np.maximum(p_cal, 1 - p_cal)
order = np.argsort(-conf)
correct = (pred == y_te.to_numpy())[order]
coverage = np.arange(1, len(order) + 1) / len(order)
acc_at = np.cumsum(correct) / np.arange(1, len(order) + 1)
plt.figure(figsize=(8, 5))
plt.plot(coverage * 100, acc_at * 100, lw=2)
plt.axvline((~unsure).mean() * 100, ls="--", color="grey"); plt.axhline(R.TARGET_ACCURACY * 100, ls=":", color="grey")
plt.text((~unsure).mean() * 100 + 1, 92, f"tau = {tau}\ncovers {(~unsure).mean():.0%}")
plt.xlabel("% of test KOIs answered (most confident first)"); plt.ylabel("accuracy on those KOIs (%)")
plt.ylim(90, 100.5); plt.title("Plot 15 - Accuracy vs coverage: abstaining on uncertain cases buys accuracy")
plt.tight_layout(); plt.savefig(C.FIG_DIR / "15_accuracy_coverage.png", dpi=120); plt.show()
""")
md(r"""**Interpretation (the key result for this feature).**
- With τ = 0.85, **82% of test KOIs are answered confidently, at 98.0% accuracy** (24 errors in 1,198). The **18% flagged "unsure" are only 73% accurate**, and they contain **72 of the 96 errors (75%)**.
- So the warning is **useful and verifiable**: it concentrates three-quarters of the mistakes into one-fifth of the cases. Astronomers could spend their follow-up telescope time there.
- The 97% target was set on training data. On unseen test data the confident group reached 98.0%, so the rule generalised.
- Plot 15 shows the trade-off. Answering fewer KOIs (most confident first) gives higher accuracy.""")

md("### 12.3 Unusual-input detection")
code(r"""
detector = R.UnusualInputDetector().fit(final_pipe.named_steps["prep"], X_tr)
u_te, u_ca = detector.is_unusual(X_te), detector.is_unusual(candidates)
print(f"Distance threshold (99th percentile of training): {detector.threshold:.2f}")

# Synthetic shifted inputs: do we catch inputs that do not look like any real KOI?
shift_rng = np.random.default_rng(C.SEED)
X_shuf = X_te.apply(lambda c: c.sample(frac=1, random_state=int(shift_rng.integers(1e9))).to_numpy())   # mix features of different KOIs
X_x10 = X_te.copy()
cols = shift_rng.integers(0, 12, len(X_x10))
for r, j in enumerate(cols):
    X_x10.iat[r, j] = X_x10.iat[r, j] * (10 if shift_rng.random() < .5 else .1)
ood = pd.DataFrame({"share flagged unusual": [detector.is_unusual(X_tr).mean(), u_te.mean(), u_ca.mean(),
                                               detector.is_unusual(X_shuf).mean(), detector.is_unusual(X_x10).mean()]},
                   index=["training KOIs (by design ~1%)", "test KOIs", "unsolved candidates",
                          "synthetic: features mixed between KOIs", "synthetic: one feature x10 or /10"])
ood.round(3)
""")
code(r"""
status_te = R.status(p_cal, tau, u_te)
summ = []
for s in ["confident", "unsure", "unusual"]:
    m = status_te == s
    summ.append({"status": s, "test KOIs": m.sum(), "share": m.mean(),
                 "accuracy": (pred[m] == y_te[m]).mean() if m.any() else np.nan})
summ.append({"status": "flagged (unsure or unusual)", "test KOIs": (status_te != "confident").sum(),
             "share": (status_te != "confident").mean(),
             "accuracy": (pred[status_te != "confident"] == y_te[status_te != "confident"]).mean()})
status_table = pd.DataFrame(summ).set_index("status")
status_table.round(3)
""")
md(r"""**Interpretation.**
- On real KOIs the detector flags about 1% (by design). On **synthetic, physically inconsistent inputs** it flags **15%** (features mixed between KOIs) and **38%** (one feature off by ×10). So it does catch inputs that don't look like real Kepler signals. That matters in the app, where a user can type anything.
- **Honest finding:** the few test KOIs flagged as unusual (17) were all classified **correctly**. They are extreme eclipsing binaries, far from everything but obviously fake. So "unusual" means *the model is extrapolating*, not necessarily *the model is wrong*. The **unsure zone** is the part that catches the actual errors.
- **Combined:** flagged cases (unsure or unusual) are 75% accurate, versus **98% for confident cases**.""")

md("### 12.4 Reliability on the unsolved candidates")
code(r"""
p_ca = iso.predict(final_pipe.predict_proba(candidates[C.FEATURES])[:, 1])
st_ca = pd.Series(R.status(p_ca, tau, u_ca))
pd.DataFrame({"test set": pd.Series(status_te).value_counts(normalize=True),
              "candidates": st_ca.value_counts(normalize=True)}).round(3)
""")
md(r"""**Interpretation.** On the unsolved candidates, **41% fall in the unsure zone**, against 18% on the test set. That fits what we saw in EDA and Stage 3: candidates are weaker, smaller signals, and the model is genuinely less sure about them. Instead of quietly giving a confident-looking but doubtful verdict for 1,873 candidates, the system now says *which* ones it can't decide. In practice the ~58% marked confident are the ones a scientist could triage first.""")

code(r"""
joblib.dump({"calibration": rel, "detector": detector, "target_accuracy": R.TARGET_ACCURACY}, C.MODEL_DIR / "reliability.joblib")
registry["reliability_report"] = {
    "tau_final": tau,
    "status_table": status_table.reset_index().to_dict("records"),
    "calibration_table": cal_table.reset_index().to_dict("records"),
    "ood_table": ood.reset_index().rename(columns={"index": "data"}).to_dict("records"),
}
registry["shap_report"] = {"perm_rank_corr": rho, "rf_rank_corr": rf_rank,
                           "faithfulness": faith.reset_index().to_dict("records"),
                           "stability": stab.reset_index().to_dict("records"),
                           "global": mean_abs.sort_values(ascending=False).to_dict()}
M.save_registry(registry)
print("Saved models/reliability.joblib and updated registry.json")
""")

md(r"""
## 13. References for the advanced features
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS 30.
- Lundberg, S. M., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence 2, 56–67.
- Alvarez-Melis, D., & Jaakkola, T. (2018). *On the Robustness of Interpretability Methods.* ICML Workshop on Human Interpretability (stability testing).
- Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning.* ICML.
- Zadrozny, B., & Elkan, C. (2002). *Transforming classifier scores into accurate multiclass probability estimates.* KDD (isotonic calibration).
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML (expected calibration error).
- Chow, C. K. (1970). *On optimum recognition error and reject tradeoff.* IEEE Trans. Information Theory 16(1).
- Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks.* NeurIPS 30.
- Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). *Out-of-Distribution Detection with Deep Nearest Neighbors.* ICML.
- SHAP documentation: https://shap.readthedocs.io · scikit-learn calibration guide: https://scikit-learn.org/stable/modules/calibration.html
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "exoplanet_hunter.ipynb"
nbf.write(nb, out)
print("wrote", out)
