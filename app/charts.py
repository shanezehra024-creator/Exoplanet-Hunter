"""Plotly figures for the app (all dark-themed)."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PLANET, FAKE, ACCENT = "#4cc9f0", "#f72585", "#ffd166"
BG = "rgba(0,0,0,0)"
LAYOUT = dict(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor="rgba(10,14,35,0.6)",
              font=dict(family="Inter, sans-serif", size=13), margin=dict(l=40, r=20, t=50, b=40))


def gauge(p, threshold, tau=None):
    color = PLANET if p >= threshold else FAKE
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44}},
        title={"text": "P(planet)"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, threshold * 100], "color": "rgba(247,37,133,0.15)"},
                         {"range": [threshold * 100, 100], "color": "rgba(76,201,240,0.15)"}]
                        + ([{"range": [(1 - tau) * 100, tau * 100], "color": "rgba(255,209,102,0.22)"}] if tau else []),
               "threshold": {"line": {"color": ACCENT, "width": 4}, "value": threshold * 100}}))
    fig.update_layout(**{**LAYOUT, "height": 260, "margin": dict(l=30, r=30, t=60, b=10)})
    return fig


def all_models_bar(probs: dict, threshold, selected):
    names = list(probs)
    vals = [probs[n] * 100 for n in names]
    colors = [PLANET if v / 100 >= threshold else FAKE for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors,
                           marker_line_width=[3 if n == selected else 0 for n in names],
                           marker_line_color=ACCENT,
                           text=[f"{v:.1f}%" for v in vals], textposition="auto"))
    fig.add_vline(x=threshold * 100, line_dash="dash", line_color=ACCENT,
                  annotation_text="threshold", annotation_position="top")
    fig.update_layout(**LAYOUT, height=280, title="All five tuned models on this input",
                      xaxis=dict(range=[0, 100], title="P(planet) %"))
    return fig


def what_if(xs, ps, feature_label, current_x, current_p, threshold, log_x):
    fig = go.Figure()
    fig.add_hrect(y0=threshold * 100, y1=100, fillcolor=PLANET, opacity=0.08, line_width=0)
    fig.add_hrect(y0=0, y1=threshold * 100, fillcolor=FAKE, opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=xs, y=np.asarray(ps) * 100, mode="lines", line=dict(color=ACCENT, width=3),
                             name="P(planet)"))
    fig.add_trace(go.Scatter(x=[current_x], y=[current_p * 100], mode="markers",
                             marker=dict(size=14, color="white", line=dict(color=ACCENT, width=3)),
                             name="your input"))
    fig.update_layout(**LAYOUT, height=330, title=f"What if only {feature_label} changed?",
                      yaxis=dict(range=[0, 100], title="P(planet) %"), xaxis_title=feature_label,
                      showlegend=False)
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def feature_position(train, feature, label, value, log_x):
    fig = go.Figure()
    data = train[feature].dropna()
    x = np.log10(data) if log_x else data
    bins = np.linspace(x.min(), x.max(), 60)
    for lab, name, col in [(1, "Confirmed", PLANET), (0, "False positive", FAKE)]:
        sub = x[train.loc[data.index, "label"] == lab]
        h, e = np.histogram(sub, bins=bins, density=True)
        fig.add_trace(go.Bar(x=(10 ** ((e[:-1] + e[1:]) / 2)) if log_x else (e[:-1] + e[1:]) / 2, y=h,
                             name=name, marker_color=col, opacity=0.55))
    fig.add_vline(x=value, line_color="white", line_width=3, annotation_text="your input")
    fig.update_layout(**LAYOUT, barmode="overlay", height=330, bargap=0,
                      title=f"Where your {label} sits among training KOIs", xaxis_title=label,
                      yaxis_title="density", legend=dict(orientation="h", y=1.1, x=0.4))
    if log_x:
        fig.update_xaxes(type="log")
    return fig


def _circle(cx, cy, r, n=80):
    t = np.linspace(0, 2 * np.pi, n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def size_comparison(radius_earth):
    """Earth, Neptune, Jupiter and the input object drawn to scale (radius in Earth radii)."""
    bodies = [("Earth", 1.0, "#3a86ff"), ("Neptune", 3.88, "#4895ef"),
              ("Jupiter", 11.21, "#e9c46a"), ("This object", radius_earth, ACCENT)]
    capped = radius_earth > 40
    if capped:
        bodies[-1] = ("This object (not to scale)", 40.0, FAKE)
    fig = go.Figure()
    x = 0.0
    for name, r, col in bodies:
        x += r
        cx, cy = _circle(x, r, r)
        fig.add_trace(go.Scatter(x=cx, y=cy, fill="toself", fillcolor=col, line=dict(color=col),
                                 mode="lines", name=name, hoverinfo="name"))
        fig.add_annotation(x=x, y=-max(3, 0.12 * x), text=f"{name}<br>{r if not (capped and 'object' in name) else radius_earth:,.2f} R_E",
                           showarrow=False, font=dict(size=11))
        x += r + 4
    fig.update_layout(**LAYOUT, height=300, showlegend=False, title="Size compared with Earth, Neptune and Jupiter",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    return fig


def _overlap_area(d, r):
    """Area of overlap between a unit circle (star) and a circle of radius r at distance d."""
    if d >= 1 + r:
        return 0.0
    if d <= abs(1 - r):
        return np.pi * min(1, r) ** 2
    a = r ** 2 * np.arccos((d ** 2 + r ** 2 - 1) / (2 * d * r))
    b = np.arccos((d ** 2 + 1 - r ** 2) / (2 * d))
    c = 0.5 * np.sqrt((-d + r + 1) * (d + r - 1) * (d - r + 1) * (d + r + 1))
    return a + b - c


def transit_simulation(depth_ppm, impact, duration_h, n_frames=60):
    """Idealised animation: uniform dark disk crossing a uniform bright star.

    SIMULATION ONLY: the NASA table gives summary numbers, not the real light curve.
    """
    k = min(np.sqrt(depth_ppm / 1e6), 0.95)       # planet/star radius ratio (capped for drawing)
    k_draw = max(k, 0.06)                         # tiny planets enlarged in the picture only
    b = min(impact, 1 + k - 1e-3)                 # keep a visible crossing for display
    half = np.sqrt(max((1 + k) ** 2 - b ** 2, 1e-6))
    xs = np.linspace(-half * 1.4, half * 1.4, n_frames)
    hours = xs / half * duration_h / 2
    flux = np.array([1 - _overlap_area(np.hypot(x, b), k) / np.pi for x in xs])
    flux_ppm = (flux - 1) * 1e6

    fig = make_subplots(rows=1, cols=2, column_widths=[0.42, 0.58],
                        subplot_titles=("View of the star", "Brightness over time"))
    sx, sy = _circle(0, 0, 1)
    fig.add_trace(go.Scatter(x=sx, y=sy, fill="toself", fillcolor="#ffb703", line=dict(color="#fb8500"),
                             mode="lines", hoverinfo="skip"), 1, 1)
    px, py = _circle(xs[0], -b, k_draw)
    fig.add_trace(go.Scatter(x=px, y=py, fill="toself", fillcolor="#111", line=dict(color="#555"),
                             mode="lines", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=hours, y=flux_ppm, mode="lines", line=dict(color="rgba(255,255,255,0.2)", dash="dot"),
                             hoverinfo="skip"), 1, 2)
    fig.add_trace(go.Scatter(x=hours[:1], y=flux_ppm[:1], mode="lines+markers",
                             line=dict(color=ACCENT, width=3), marker=dict(size=4)), 1, 2)
    frames = []
    for i in range(n_frames):
        px, py = _circle(xs[i], -b, k_draw)
        frames.append(go.Frame(data=[go.Scatter(x=px, y=py), go.Scatter(x=hours[:i + 1], y=flux_ppm[:i + 1])],
                               traces=[1, 3], name=str(i)))
    fig.frames = frames
    lim = 1.4 * half + k
    fig.update_xaxes(range=[-lim, lim], visible=False, row=1, col=1)
    fig.update_yaxes(range=[-1.6, 1.6], visible=False, scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title_text="hours from mid-transit", row=1, col=2)
    fig.update_yaxes(title_text="brightness change (ppm)", range=[flux_ppm.min() * 1.15 - 1, -flux_ppm.min() * 0.15 + 1],
                     row=1, col=2)
    fig.update_layout(**LAYOUT, height=360, showlegend=False,
                      title="SIMULATION - idealised transit, not real Kepler data",
                      updatemenus=[dict(type="buttons", x=0.0, y=-0.08, xanchor="left", bgcolor="#4cc9f0",
                                       font=dict(color="#0b0f24"), buttons=[
                          dict(label="▶ Play", method="animate",
                               args=[None, {"frame": {"duration": 60, "redraw": True}, "fromcurrent": False,
                                            "transition": {"duration": 0}}])])])
    return fig


def confusion(cm, title):
    labels = ["False positive", "Planet"]
    fig = go.Figure(go.Heatmap(z=cm, x=[f"pred {l}" for l in labels], y=[f"true {l}" for l in labels],
                               colorscale="Blues", showscale=False, text=cm, texttemplate="%{text}",
                               textfont={"size": 20}))
    fig.update_layout(**LAYOUT, height=330, title=title, yaxis=dict(autorange="reversed"))
    return fig


def metrics_vs_threshold(th_grid, curves: dict, threshold):
    fig = go.Figure()
    for name, ys in curves.items():
        fig.add_trace(go.Scatter(x=th_grid, y=ys, mode="lines", name=name))
    fig.add_vline(x=threshold, line_color=ACCENT, line_dash="dash")
    fig.update_layout(**LAYOUT, height=330, title="Test-set metrics as the threshold moves",
                      xaxis_title="decision threshold", yaxis=dict(range=[0, 1]))
    return fig


def comparison_bars(table, metric_cols):
    fig = go.Figure()
    for m in metric_cols:
        fig.add_trace(go.Bar(x=table.index, y=table[m], name=m))
    fig.update_layout(**LAYOUT, barmode="group", height=360, yaxis=dict(range=[0.5, 1]),
                      title="Test-set scores of the tuned models (threshold 0.5)")
    return fig


def shap_bars(table, base, units, n=12):
    t = table.head(n).iloc[::-1]
    colors = [PLANET if v > 0 else FAKE for v in t.contribution]
    labels = [f"{l} = {v:,.0f}" if abs(v) >= 1000 else f"{l} = {v:.3g}" for l, v in zip(t.label, t.value)]
    fig = go.Figure(go.Bar(x=t.contribution, y=labels, orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" for v in t.contribution], textposition="outside"))
    fig.add_vline(x=0, line_color="white", line_width=1)
    fig.update_layout(**LAYOUT, height=420,
                      title=f"Why? Contribution of each input (SHAP, {units}); start = average KOI ({base:+.2f})",
                      xaxis_title=f"← towards false positive   |   towards planet → ({units})")
    return fig
