# 🪐 Exoplanet Hunter: "Planet or Fake?"

An end-to-end machine learning system that decides whether a dip in a star's brightness seen by NASA's
Kepler telescope is a **real planet** or a **false positive**. It includes a full Jupyter notebook, five tuned models, an
interactive Streamlit web app and two research-based advanced features: **SHAP explanations** and **reliability warnings**.

*Course: Machine Learning Fundamentals (AIC354), Lab Project. Individual submission.*

---

## 1. Problem and data

| | |
|---|---|
| **Task** | Binary classification on structured data: CONFIRMED planet (1) vs FALSE POSITIVE (0) |
| **Source** | NASA Exoplanet Archive, Kepler Objects of Interest *cumulative* table, DOI [10.26133/NEA4](https://doi.org/10.26133/NEA4) |
| **Downloaded** | 12 Dec 2026, 22:41 (timestamp in the file header). 9,564 rows × 49 columns |
| **Usable records** | **7,328** labelled KOIs (2,746 confirmed, 4,582 false positive) from 6,424 stars. No augmentation or resampling |
| **Unsolved cases** | 1,873 CANDIDATE KOIs, kept out of training/testing and scored in the app |
| **Features (12)** | orbital period, transit duration, transit depth, planet radius, equilibrium temperature, insolation, impact parameter, signal-to-noise, star temperature, star surface gravity, star radius, star brightness |

The raw file is included at `data/raw/koi_cumulative_2026-12-12.csv`. Retrieval instructions are in [`data/README_DATA.md`](data/README_DATA.md).

## 2. Method in one screen

1. **Cleaning:** no duplicates. 4 physically impossible values (≤ 0) were set to missing. 363 rows with no transit/star fit were dropped (257 of them false positives: keeping them would teach "missing = fake").
2. **Leakage removal:** NASA's own vetting outputs (`koi_score`, `koi_pdisposition`, `koi_fpflag_*`), names, IDs, dates, sky position and pipeline fields were dropped. Example: `koi_pdisposition` matches the label 99.9% of the time.
3. **Split by star:** `StratifiedGroupKFold` puts 80% in train (5,861) and 20% in test (1,467). **No star appears in both.**
4. **Pipeline** (fitted on training data only): log10 of 8 skewed features → median imputation → standard scaling → model.
5. **Five models**, each tuned with **grouped 5-fold CV on the training set** (ROC-AUC). The test set was used once.
6. **Advanced features** (section 5).

## 3. Results (held-out test set, 1,467 KOIs from unseen stars)

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **XGBoost (final)** | 0.977 | **0.934** | **0.899** | 0.927 | **0.913** | **0.981** |
| SVM (RBF) | 0.976 | 0.928 | 0.887 | 0.925 | 0.906 | 0.978 |
| Random Forest | 0.971 | 0.925 | 0.873 | 0.936 | 0.904 | 0.976 |
| KNN | 0.961 | 0.917 | 0.852 | **0.942** | 0.895 | 0.964 |
| Logistic Regression | 0.858 | 0.776 | 0.688 | 0.738 | 0.712 | 0.860 |

Majority-class baseline accuracy: 0.625. Values are rounded to 3 decimals, and the exact values are in `reports/test_comparison.csv`.
**Final model: XGBoost.** It had the best CV ROC-AUC (the selection rule fixed before testing). It is statistically tied with SVM on test (bootstrap CI of the AUC difference includes 0). It was chosen on practical grounds: fast, exact SHAP explanations and fast predictions.

## 4. Web application

```
streamlit run app/app.py        # Windows: double-click run_app.bat
```

| Page | What you can do |
|---|---|
| 🔭 **Classify a signal** | Enter 12 validated measurements or load 5 example cases from the test set. Get a large verdict, a P(planet) gauge and a reliability badge. Tabs: **Why? (SHAP)**, **Compare & what-if** (all 5 models; vary one feature), **Size vs Earth** (to scale), **Transit simulation** (animated, clearly labelled *simulation*) |
| 🌌 **Unsolved cases** | Score all 1,873 candidates live. Filter by probability, size and reliability, then open any candidate in the classifier |
| 📊 **Model performance** | CV/test table and chart, live confusion matrix and threshold curves, reliability and SHAP evidence tables |
| ℹ️ **About** | Data, method, limitations |

**Sidebar controls:** algorithm (5 models); a model *setting* that switches between **15 real pre-trained configurations** (each model's tuned version + 2 variants of its main hyperparameter, so no fake sliders); decision threshold; calibrated / raw probabilities.

## 5. Advanced features (research contributions)

### 5.1 SHAP explanations (interpretability)
Every prediction is broken down into one contribution per input. **Base value + sum of contributions = model output.**
TreeExplainer (exact) is used for XGBoost/Random Forest, and PermutationExplainer (approximate) for the other models.

| Evidence (final model, test set) | Result |
|---|---|
| Additivity error | ~0.00003 log-odds (correct) |
| Agreement with permutation importance (Spearman) | 0.92 |
| Faithfulness: change in P(planet) when the top-1 SHAP feature is replaced by the training median | **0.18** vs 0.04 for a random feature (16% vs 4% verdicts flipped) |
| Stability: share of top-3 features kept after retraining with 5 other seeds | **93%** |
| Stability: share of top-3 features kept under ±1% input noise | **95%** |
| XGBoost vs Random Forest global ranking (Spearman) | 0.87 |

The dependence plots rediscover the physics: radius above about 2 Jupiters, impact parameter above 1 (grazing) and very short or very long periods all point to "fake".

### 5.2 Reliability warnings (prediction reliability)
Every verdict gets a status: ✅ **confident**, ⚠️ **unsure** or 🛸 **unusual input**. All parts are fitted on training data only:
1. **Isotonic calibration** on grouped out-of-fold predictions. The ECE drops for KNN (0.041 → 0.022), Random Forest (0.030 → 0.017) and Logistic Regression (0.025 → 0.014). XGBoost and SVM were already well calibrated.
2. **Unsure zone:** calibrated P between 0.15 and 0.85, with τ = 0.85 chosen so confident training cases reach 97% accuracy.
3. **Unusual-input detection:** distance to the 10th-nearest training KOI. The input is flagged if it is above the 99th training percentile.

| Test-set status | Share | Accuracy |
|---|---|---|
| confident | 80.5% | **98.0%** |
| unsure | 18.3% | 73.2% |
| unusual | 1.2% | 100% (17 extreme eclipsing binaries) |

The unsure zone holds **72 of the 96 test errors**. The detector flags 38% of synthetic ×10-corrupted inputs. On the unsolved candidates, 41% are unsure (vs 18% on test), consistent with them being weaker signals.

### References
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions*, NeurIPS.
- Lundberg et al. (2020), *From local explanations to global understanding with explainable AI for trees*, Nature Machine Intelligence.
- Alvarez-Melis & Jaakkola (2018), *On the Robustness of Interpretability Methods*, ICML WHI.
- Niculescu-Mizil & Caruana (2005), *Predicting Good Probabilities with Supervised Learning*, ICML.
- Zadrozny & Elkan (2002), isotonic calibration, KDD.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML.
- Chow (1970), *On optimum recognition error and reject tradeoff*, IEEE Trans. Inf. Theory.
- Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks*, NeurIPS.
- Sun et al. (2022), *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML.
- NASA Exoplanet Archive, KOI cumulative table, DOI 10.26133/NEA4.

## 6. Setup and running

**Requirements:** Python **3.13** (built and tested on 3.13). Library versions are pinned in `requirements.txt`. The saved models need the same scikit-learn/XGBoost versions.

**Windows (easiest)**
1. Install Python 3.13 from python.org and tick **"Add python.exe to PATH"**.
2. Double-click `setup_windows.bat` (once; it creates `.venv` and installs everything).
3. Double-click `run_app.bat` for the app, or `run_notebook.bat` for the notebook.

**macOS / Linux**
```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py                       # the app
jupyter notebook notebooks/exoplanet_hunter.ipynb   # the notebook
```

The saved models are included, so the **app runs without re-running the notebook**. Re-running the notebook from top to bottom (about 10 minutes on a laptop) rebuilds `data/processed/`, `models/` and `reports/` and reproduces the numbers above (fixed seed 42).

## 7. Project structure

```
README.md            this file
VIVA_GUIDE.md        plain-language explanation of every stage + likely questions
PROGRESS.md          stage-by-stage log
requirements.txt     pinned libraries
*.bat                Windows setup / run scripts
data/raw/            original NASA CSV (untouched) + README_DATA.md
data/processed/      train / test / candidates after cleaning (made by the notebook)
notebooks/           exoplanet_hunter.ipynb: the complete notebook (sections 1-13)
src/config.py        features, dropped columns with reasons, seed, paths
src/data.py          load, clean, split by star
src/models.py        pipeline, 5 models + search spaces, metrics, save/load
src/explain.py       SHAP explainer, faithfulness/stability helpers
src/reliability.py   calibration, unsure zone, unusual-input detector
models/              15 trained pipelines (.joblib), registry.json, reliability.joblib
app/                 Streamlit app: app.py (pages), core.py (logic), charts.py (Plotly), style.css
reports/             figures, HTML export of the notebook, CSV results, app screenshots
tools/               build_notebook.py (script that generated the notebook)
```

## 8. Limitations
- "Confirmed" partly reflects which targets received follow-up observations (selection bias). Long-period and weak signals are under-confirmed, so the model is cautious about them.
- The model sees 12 summary numbers, not the light curve itself. The transit animation is a simulation.
- Calibration and the unsure zone are tuned on Kepler data. They may not transfer to other missions (e.g. TESS).

## 9. Acknowledgement of AI use
This project was built with the help of an AI assistant (**Claude, by Anthropic**), as allowed by the course rules when acknowledged.
The assistant helped write code, run experiments and draft documentation, working in stages that I reviewed and tested.
All scores come from actually running the code. None were invented. I have studied the code and methods (see `VIVA_GUIDE.md`) and can explain and modify them.
