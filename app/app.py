"""Exoplanet Hunter - "Planet or Fake?"   Run:  streamlit run app/app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import core
import charts
from core import C, M

st.set_page_config(page_title="Exoplanet Hunter", page_icon="🪐", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached loading
@st.cache_resource
def registry():
    return core.load_registry()


@st.cache_resource
def pipeline(filename):
    return core.load_pipeline(filename)


@st.cache_data
def split(name):
    return core.load_split(name)


@st.cache_resource
def reliability():
    return core.load_reliability()


@st.cache_resource
def explainer(filename):
    return core.make_explainer(pipeline(filename), split("train"))


REG = registry()
REL = reliability()
MODEL_NAMES = list(REG["models"])
TRAIN, TEST, CANDS = split("train"), split("test"), split("candidates")

# ------------------------------------------------------------------ session state
if "inputs" not in st.session_state:
    first = TEST[TEST.kepoi_name == list(core.EXAMPLES.values())[0]].iloc[0]
    for f in C.FEATURES:
        st.session_state[f] = float(first[f])
    st.session_state.inputs = True
    st.session_state.loaded_from = list(core.EXAMPLES)[0]
if "page" not in st.session_state:
    st.session_state.page = "🔭 Classify a signal"
if st.session_state.get("page_next"):          # page switch requested by a button
    st.session_state.page = st.session_state.pop("page_next")
# Keep input values when the classifier page is not shown (Streamlit drops unused widget state).
for _f in C.FEATURES:
    st.session_state[_f] = st.session_state[_f]


def load_row(row, source):
    for f in C.FEATURES:
        v = row[f]
        st.session_state[f] = float(v) if pd.notna(v) else float(TRAIN[f].median())
    st.session_state.loaded_from = source


def on_example():
    name = st.session_state.example_choice
    load_row(TEST[TEST.kepoi_name == core.EXAMPLES[name]].iloc[0], name)


def cfg_tau():
    return REL["calibration"][cfg["file"]]["tau"]


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🪐 Exoplanet Hunter")
    st.caption("Planet or fake? Kepler signals classified by machine learning.")
    page = st.radio("Navigate", ["🔭 Classify a signal", "🌌 Unsolved cases", "📊 Model performance", "ℹ️ About"],
                    key="page")
    st.divider()
    st.markdown("### Model")
    default_model = MODEL_NAMES.index(REG["final_model"])
    model_name = st.selectbox("Algorithm", MODEL_NAMES, index=default_model,
                              help=f"{REG['final_model']} is the final model chosen in the notebook.")
    info = REG["models"][model_name]
    cfg_name = st.selectbox(f"Setting: {info['knob']}", list(info["configs"]),
                            help="Each option is a separately trained pipeline (no retraining in the app).")
    cfg = info["configs"][cfg_name]
    st.caption(f"CV ROC-AUC of this configuration: **{cfg['cv_roc_auc']:.3f}**")
    with st.expander("Trained parameters"):
        st.json(cfg["params"])
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Say 'planet' only if P(planet) ≥ threshold. Higher = stricter.")
    calibrated = st.toggle("Calibrated probabilities", value=True,
                           help="Use probabilities corrected by isotonic calibration (fitted on training data), "
                                "so that 80% means about 80% of such KOIs are planets.")
    st.caption(f"Unsure zone for this model: P between **{1 - cfg_tau():.2f}** and **{cfg_tau():.2f}**")

PIPE = pipeline(cfg["file"])


def calib(p_raw):
    """Apply the selected model's calibrator if the toggle is on."""
    return REL["calibration"][cfg["file"]]["calibrator"].predict(p_raw) if calibrated else p_raw


# ================================================================== PAGE 1: classify
def page_classify():
    st.markdown("# 🔭 Planet or fake?")
    st.caption("Enter the measurements of a dip in a star's light, or load an example. "
               "Examples come from the held-out test set, so the models never trained on them.")

    c1, c2 = st.columns([3, 2])
    c1.selectbox("Load an example", list(core.EXAMPLES), key="example_choice", on_change=on_example,
                 index=None, placeholder="Choose an example case…")
    c2.info(f"Currently loaded: **{st.session_state.loaded_from}**")

    groups = {"🌑 Transit signal": ["koi_period", "koi_duration", "koi_depth", "koi_impact", "koi_model_snr"],
              "🪐 Object": ["koi_prad", "koi_teq", "koi_insol"],
              "⭐ Host star": ["koi_steff", "koi_slogg", "koi_srad", "koi_kepmag"]}
    groups = {k: [f for f in v if f in C.FEATURES] for k, v in groups.items()}   # follow config.FEATURES
    with st.form("inputs_form", border=True):
        cols = st.columns(3)
        for col, (title, feats) in zip(cols, groups.items()):
            col.markdown(f"**{title}**")
            for f in feats:
                s = core.FIELDS[f]
                col.number_input(f"{s['label']} ({s['unit']})" if s["unit"] else s["label"],
                                 min_value=s["min"], max_value=s["max"], step=s["step"], format=s["fmt"],
                                 key=f, help=s["help"])
        st.form_submit_button("🚀 Classify", type="primary", width="stretch")

    values = {f: st.session_state[f] for f in C.FEATURES}
    errors, warnings = core.validate(values)
    for e in errors:
        st.error(e)
    if errors:
        return
    for w in warnings:
        st.warning(w)

    X = core.to_frame(values)
    p_raw = float(core.predict_proba(PIPE, X)[0])
    rel = core.assess(REL, cfg["file"], p_raw, X, calibrated)
    p = rel["p"]
    is_planet = p >= threshold

    v1, v2 = st.columns([3, 2])
    with v1:
        cls = "planet" if is_planet else "fake"
        word = "PLANET" if is_planet else "FALSE POSITIVE"
        emoji = "🪐" if is_planet else "🚫"
        badge = {"confident": ("✅ Confident", "ok"), "unsure": ("⚠️ Unsure", "warn"),
                 "unusual": ("🛸 Unusual input", "alien")}[rel["status"]]
        st.markdown(f"""<div class="verdict {cls}"><div class="vlabel">Verdict <span class="badge {badge[1]}">{badge[0]}</span></div>
            <div class="vword">{emoji} {word}</div>
            <div class="vsub">P(planet) = <b>{p:.1%}</b> {'(calibrated)' if calibrated else '(raw)'} · threshold {threshold:.2f} · {model_name} ({cfg_name})</div></div>""",
                    unsafe_allow_html=True)
        tau = rel["tau"]
        if rel["status"] == "unsure":
            st.warning(f"**Unsure:** calibrated P(planet) = {rel['p_cal']:.3f} lies in the unsure zone "
                       f"({1 - tau:.2f}–{tau:.2f}). On the test set, cases like this were right only about 73% of the "
                       "time, against about 98% for confident cases. Treat this verdict as a lead, not an answer.")
        elif rel["status"] == "unusual":
            oor = ", ".join(core.FIELDS[f]["label"] for f in rel["out_of_range"]) or "the combination of values"
            st.error(f"**Unusual input:** this signal is far from every KOI the model was trained on "
                     f"(distance {rel['distance']:.1f} vs limit {rel['distance_limit']:.1f}). Unusual: {oor}. "
                     "The model is extrapolating, so its answer is less trustworthy.")
        else:
            st.success(f"**Confident:** calibrated P(planet) = {rel['p_cal']:.3f} is outside the unsure zone and the "
                       "input looks like real training KOIs. Confident test cases were about 98% accurate.")
        facts = core.physical_summary(values)
        chips = "".join(f'<div class="chip"><span>{k}</span><b>{v}</b></div>' for k, v in facts.items())
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    v2.plotly_chart(charts.gauge(p, threshold, rel["tau"]), width="stretch")

    tabs = st.tabs(["🧠 Why? (SHAP)", "📈 Compare & what-if", "🌍 Size vs Earth", "🎞️ Transit simulation"])

    with tabs[0]:
        ex = explainer(cfg["file"])
        vals, base = ex.explain(X)
        table = core.E.explanation_table(vals[0], X.iloc[0], {f: core.FIELDS[f]["label"] for f in C.FEATURES})
        st.markdown("**Top reasons:**\n" + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(core.reasons(table))))
        st.plotly_chart(charts.shap_bars(table, float(base[0]), ex.units), width="stretch")
        st.caption(f"Method: {ex.method} for {model_name}. Average KOI + all bars = this model's raw output "
                   f"({'log-odds' if ex.units == 'log-odds' else 'probability'}). Explanations are of the raw model, "
                   "before calibration. In tests, the top-ranked features changed predictions ~4-5× more than random "
                   "ones, and 93% of top-3 features stayed the same when the model was retrained with other seeds.")

    with tabs[1]:
        probs = {}
        for name in MODEL_NAMES:
            f = REG["models"][name]["configs"]["Tuned (best CV)"]["file"]
            pr = core.predict_proba(pipeline(f), X)
            probs[name] = float(REL["calibration"][f]["calibrator"].predict(pr)[0] if calibrated else pr[0])
        probs[model_name] = p if cfg_name == "Tuned (best CV)" else probs[model_name]
        st.plotly_chart(charts.all_models_bar(probs, threshold, model_name), width="stretch")
        agree = sum((q >= threshold) == is_planet for q in probs.values())
        st.caption(f"{agree} of 5 tuned models agree with the verdict at this threshold.")

        a, b = st.columns(2)
        feat = a.selectbox("Feature to vary", C.FEATURES, index=C.FEATURES.index("koi_prad"),
                           format_func=lambda f: core.FIELDS[f]["label"])
        log_x = feat in C.LOG_FEATURES
        lo, hi = TRAIN[feat].quantile([0.01, 0.99])
        lo, hi = min(lo, values[feat]), max(hi, values[feat])
        xs = np.geomspace(max(lo, 1e-3), hi, 80) if log_x else np.linspace(lo, hi, 80)
        sweep = pd.concat([X] * len(xs), ignore_index=True)
        sweep[feat] = xs
        ps = calib(core.predict_proba(PIPE, sweep))
        a.plotly_chart(charts.what_if(xs, ps, core.FIELDS[feat]["label"], values[feat], p, threshold, log_x),
                       width="stretch")
        b.plotly_chart(charts.feature_position(TRAIN, feat, core.FIELDS[feat]["label"], values[feat], log_x),
                       width="stretch")
        st.caption("Left: the selected model's prediction if only this one feature changed (others fixed). "
                   "Right: where your value falls among confirmed planets and false positives in the training data.")

    with tabs[2]:
        st.plotly_chart(charts.size_comparison(values["koi_prad"]), width="stretch")
        exp = core.expected_radius(values["koi_depth"], values["koi_srad"])
        st.caption(f"Entered radius {values['koi_prad']:.2f} Earth radii. Depth and star size imply about {exp:.2f} Earth radii "
                   "(approximate: Rp ≈ R★ × √depth).")

    with tabs[3]:
        st.warning("⚠️ **Simulation.** The NASA table contains summary numbers, not the raw light curve. "
                   "This animation is an idealised picture built from your depth, impact parameter and duration.")
        st.plotly_chart(charts.transit_simulation(values["koi_depth"], values["koi_impact"], values["koi_duration"]),
                        width="stretch")
        if np.sqrt(values["koi_depth"] / 1e6) < 0.06:
            st.caption("The planet is enlarged in the left picture so it is visible; the brightness curve uses its true size.")


# ================================================================== PAGE 2: candidates
def page_candidates():
    st.markdown("# 🌌 Unsolved cases")
    st.caption(f"{len(CANDS):,} Kepler CANDIDATES that astronomers have not yet confirmed or rejected. "
               "They were never used in training or testing. These are genuine predictions with no known answer.")
    c = CANDS.copy()
    p_raw = core.predict_proba(PIPE, c)
    p_cal, stat = core.assess_many(REL, cfg["file"], p_raw, c)
    c["P(planet)"] = p_cal if calibrated else p_raw
    c["verdict"] = np.where(c["P(planet)"] >= threshold, "🪐 planet", "🚫 false positive")
    c["reliability"] = pd.Series(stat).map({"confident": "✅ confident", "unsure": "⚠️ unsure",
                                            "unusual": "🛸 unusual"}).to_numpy()

    a, b, d, e = st.columns(4)
    a.metric("Predicted planets", f"{(c['P(planet)'] >= threshold).sum():,}")
    b.metric("Predicted false positives", f"{(c['P(planet)'] < threshold).sum():,}")
    d.metric("Unsure or unusual", f"{(stat != 'confident').sum():,} ({(stat != 'confident').mean():.0%})")
    e.metric("Model", f"{model_name}")
    only_conf = st.toggle("Show only confident predictions", value=False)

    f1, f2 = st.columns(2)
    pr = f1.slider("P(planet) range", 0.0, 1.0, (0.0, 1.0), 0.05)
    rr = f2.slider("Planet radius range (Earth radii)", 0.0, 30.0, (0.0, 30.0), 0.5)
    m = c["P(planet)"].between(*pr) & c["koi_prad"].between(*rr)
    if only_conf:
        m &= stat == "confident"
    show = c[m].sort_values("P(planet)", ascending=False)

    import plotly.express as px
    fig = px.scatter(show, x="koi_period", y="koi_prad", color="P(planet)", log_x=True, log_y=True,
                     color_continuous_scale=[[0, charts.FAKE], [threshold, "#7b2cbf"], [1, charts.PLANET]],
                     range_color=[0, 1], hover_name="kepoi_name",
                     labels={"koi_period": "Orbital period (days)", "koi_prad": "Radius (Earth radii)"})
    fig.update_layout(**charts.LAYOUT, height=420, title=f"{len(show):,} candidates shown")
    fig.update_xaxes(dtick=1); fig.update_yaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")

    st.dataframe(show[["kepoi_name", "P(planet)", "verdict", "reliability", "koi_prad", "koi_period", "koi_teq", "koi_model_snr"]]
                 .rename(columns={"koi_prad": "radius Earth radii", "koi_period": "period d", "koi_teq": "temp K",
                                  "koi_model_snr": "SNR"}),
                 width="stretch", hide_index=True, height=300,
                 column_config={"P(planet)": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})

    pick = st.selectbox("Open a candidate in the classifier", show["kepoi_name"], index=None,
                        placeholder="Choose a KOI…")
    if pick and st.button("🔭 Open in classifier", type="primary"):
        load_row(c[c.kepoi_name == pick].iloc[0], f"{pick} (unsolved candidate)")
        st.session_state.page_next = "🔭 Classify a signal"
        st.rerun()


# ================================================================== PAGE 3: performance
def page_performance():
    st.markdown("# 📊 Model performance")
    st.caption(f"Held-out test set: {len(TEST):,} KOIs from stars never seen in training. "
               "Models were tuned with grouped 5-fold cross-validation on the training set only.")
    rows = []
    for name, m in REG["models"].items():
        rows.append({"model": name, "CV ROC-AUC": m["configs"]["Tuned (best CV)"]["cv_roc_auc"], **m["test"]})
    table = pd.DataFrame(rows).set_index("model").round(3)
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#1d3557"), width="stretch")
    st.plotly_chart(charts.comparison_bars(table, ["accuracy", "precision", "recall", "f1", "roc_auc"]),
                    width="stretch")

    st.markdown(f"### Live: **{model_name} ({cfg_name})** at threshold **{threshold:.2f}**")
    proba = calib(core.predict_proba(PIPE, TEST))
    y = TEST[C.TARGET].to_numpy()
    mt = M.metrics(y, proba, threshold)
    cols = st.columns(5)
    for c, k in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        c.metric(k, f"{mt[k]:.3f}")
    a, b = st.columns(2)
    a.plotly_chart(charts.confusion(M.conf_matrix(y, proba, threshold), "Confusion matrix (test set)"),
                   width="stretch")
    grid = np.linspace(0.05, 0.95, 19)
    curves = {k: [M.metrics(y, proba, t)[k] for t in grid] for k in ["precision", "recall", "f1", "accuracy"]}
    b.plotly_chart(charts.metrics_vs_threshold(grid, curves, threshold), width="stretch")
    st.caption("Move the threshold in the sidebar: a higher threshold means fewer false alarms (higher precision) "
               "but more missed planets (lower recall).")

    st.markdown("## 🛡️ Reliability evidence (final model, test set)")
    rr = REG["reliability_report"]
    st.dataframe(pd.DataFrame(rr["status_table"]).set_index("status").style.format(
        {"share": "{:.1%}", "accuracy": "{:.1%}"}), width="stretch")
    st.caption(f"Unsure zone: calibrated P between {1 - rr['tau_final']:.2f} and {rr['tau_final']:.2f}, chosen on training "
               "data so confident cases reach 97% accuracy.")
    c1, c2 = st.columns(2)
    c1.markdown("**Calibration error (ECE, lower is better)**")
    c1.dataframe(pd.DataFrame(rr["calibration_table"]).set_index("model")[["ECE raw", "ECE calibrated"]]
                 .style.format("{:.3f}"), width="stretch")
    c2.markdown("**Unusual-input detector: share flagged**")
    c2.dataframe(pd.DataFrame(rr["ood_table"]).set_index("data").style.format("{:.1%}"), width="stretch")

    st.markdown("## 🧠 Explanation evidence (SHAP, final model)")
    sr = REG["shap_report"]
    c1, c2 = st.columns(2)
    c1.markdown("**Faithfulness: replace k features with the training median**")
    c1.dataframe(pd.DataFrame(sr["faithfulness"]).set_index(["k", "features replaced"]).style.format("{:.3f}"),
                 width="stretch")
    c2.markdown("**Stability of each KOI's explanation**")
    c2.dataframe(pd.DataFrame(sr["stability"]).set_index("test").style.format("{:.3f}"), width="stretch")
    st.caption(f"SHAP vs permutation-importance ranking agreement: {sr['perm_rank_corr']:.2f} · "
               f"XGBoost vs Random Forest ranking agreement: {sr['rf_rank_corr']:.2f} (Spearman).")


# ================================================================== PAGE 4: about
def page_about():
    st.markdown("# ℹ️ About")
    st.markdown(f"""
**Data.** NASA Exoplanet Archive, Kepler Objects of Interest *cumulative* table (DOI 10.26133/NEA4), downloaded 12 Dec 2026.
After cleaning there are {REG['train_rows'] + REG['test_rows']:,} labelled KOIs (CONFIRMED vs FALSE POSITIVE), split **by star**
into {REG['train_rows']:,} training and {REG['test_rows']:,} test rows.

**Features.** 12 physical measurements only. NASA's vetting outputs (score, flags, dispositions), names, IDs and dates
were removed to avoid leakage.

**Models.** Logistic Regression, KNN, SVM, Random Forest and XGBoost, each in a pipeline
(log10 → median imputation → scaling → model), tuned with grouped cross-validation. Final model: **{REG['final_model']}**.

**Advanced features.** (1) SHAP explanations for every prediction, tested for faithfulness and stability.
(2) Reliability warnings: isotonic calibration, an "unsure" zone and unusual-input detection.
Evidence is on the Model performance page.

**Limitations.** "Confirmed" partly depends on which stars received follow-up observations. Candidates are mostly
weak, small signals, harder than the test set. The transit animation is a simulation, not real data.

*AI assistance (Claude) was used in building this project, as acknowledged in the README.*
""")


{"🔭 Classify a signal": page_classify, "🌌 Unsolved cases": page_candidates,
 "📊 Model performance": page_performance, "ℹ️ About": page_about}[page]()
