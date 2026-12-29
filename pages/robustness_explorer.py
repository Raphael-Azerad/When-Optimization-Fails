"""Page 3: Robustness Explorer -- payload distributions under hypothetical uncertainty."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wof.config import Design, DesignArrays, Environment
from wof.uncertainty import Tolerances, monte_carlo, rank_importance, robust_stats
from wof.viz import app_common as ac
from wof.viz.style import plotly_layout

ac.page_setup("Robustness Explorer")
ac.header("Page 3 · Uncertainty", "Robustness Explorer",
          "A design is never built exactly as drawn, and objects, motors and pads vary. Each mechanism below is "
          "re-simulated under many random realizations of its dimensions and operating conditions. Failed "
          "realizations (no contact, no entry) stay in the distribution with zero payload.")

FALLBACK = {
    "Brief example B (b = 115.0)": dict(r=20.0, L=60.0, h=0.0, b=115.0),
    "Brief example A (b = 117.3)": dict(r=20.0, L=60.0, h=0.0, b=117.3),
}


def presets() -> dict:
    out = {}
    p = ac.METRICS / "robust_presets.json"
    if p.exists():
        out.update({k: {kk: v[kk] for kk in ("r", "L", "h", "b")} for k, v in json.loads(p.read_text()).items()})
    out.update(FALLBACK)
    return out


P = presets()
names = list(P)
COLORS = ["#257de0", "#f47230"]

with st.sidebar:
    st.markdown("### Mechanisms")
    pick = [st.selectbox("Design 1", names, index=0), st.selectbox("Design 2", names, index=min(1, len(names) - 1))]
    st.markdown("### Uncertainty (± half-width)")
    geo = st.slider("Manufacturing tolerance scale", 0.0, 4.0, 1.0, 0.25,
                    help="Multiplies r ±0.15, L ±0.20, h ±0.20, b ±0.25 mm")
    wid = st.slider("Object width ± (mm)", 0.0, 2.0, 1.0, 0.1)
    tq = st.slider("Motor torque ± (%)", 0, 30, 10, 1)
    stiff = st.slider("Pad stiffness ± (%)", 0, 50, 20, 1)
    mu_lo, mu_hi = st.slider("Friction coefficient range", 0.05, 0.8, (0.25, 0.45), 0.01)
    st.markdown("### Task")
    m_req = st.slider("Required payload (kg)", 0.05, 1.5, 0.5, 0.05)
    n_real = st.select_slider("Monte Carlo realizations", [256, 1024, 4096, 16384], value=4096)
    seed = st.number_input("Random seed", 0, 10_000, 1, 1)

base = Tolerances()
tol = Tolerances(r=base.r * geo, L=base.L * geo, h=base.h * geo, b=base.b * geo, W=wid, tau_rel=tq / 100,
                 k_rel=stiff / 100, mu_lo=mu_lo, mu_hi=mu_hi)
env = Environment()


@st.cache_data(show_spinner="Running Monte Carlo...")
def run(design: tuple, tol_d: dict, n: int, seed: int, m_req: float):
    d = DesignArrays.single(Design(*design), env)
    mc = monte_carlo(d, n, seed, Tolerances(**tol_d), env)
    st_ = {k: float(v[0]) for k, v in robust_stats(mc, m_req).items()}
    imp = rank_importance(mc, 0)
    return mc["payload"][0], mc["status"][0], st_, imp


results = []
for nm in pick:
    v = P[nm]
    results.append(run((v["r"], v["L"], v["h"], v["b"]), tol.as_dict(), int(n_real), int(seed), float(m_req)))

nominal = [ac.evaluate_design(Design(**P[nm]), env) for nm in pick]

cols = st.columns(2, gap="large")
for j, (nm, (_, _, s, _)) in enumerate(zip(pick, results)):
    with cols[j]:
        st.markdown(f"### <span style='color:{COLORS[j]}'>■</span> {nm}", unsafe_allow_html=True)
        v = P[nm]
        st.markdown(f'<div class="wof-note">r {v["r"]:.2f} · L {v["L"]:.2f} · h {v["h"]:.2f} · b {v["b"]:.2f} mm · '
                    f'nominal compression available {nominal[j]["delta_avail"]:.2f} mm</div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.markdown(ac.stat("Nominal payload", f"{ac.to_kg(nominal[j]['N_C'], env):.3f} kg", "no uncertainty")
                    + ac.stat("Mean", f"{s['mean']:.3f} kg"), unsafe_allow_html=True)
        c2.markdown(ac.stat("5th percentile", f"{s['q05']:.3f} kg", "95% of builds hold at least this")
                    + ac.stat("Median", f"{s['median']:.3f} kg"), unsafe_allow_html=True)
        c3.markdown(ac.stat(f"P(payload ≥ {m_req:.2f} kg)", f"{100 * s['p_success']:.1f}%")
                    + ac.stat("P(no contact / no entry)", f"{100 * s['p_geometric_failure']:.1f}%"),
                    unsafe_allow_html=True)

st.markdown("## Payload distributions")
c1, c2 = st.columns(2, gap="large")
hist = go.Figure()
ecdf = go.Figure()
hi = max(float(r[0].max()) for r in results) * 1.05 + 1e-6
bins = np.linspace(0, hi, 61)
for j, (pay, *_) in enumerate(results):
    cnt, edges = np.histogram(pay, bins=bins)
    hist.add_trace(go.Bar(x=0.5 * (edges[1:] + edges[:-1]), y=cnt / pay.size, width=np.diff(edges) * 0.92,
                          marker_color=COLORS[j], opacity=0.55, name=f"Design {j + 1}",
                          hovertemplate="%{x:.3f} kg: %{y:.1%}<extra>Design " + str(j + 1) + "</extra>"))
    xs = np.sort(pay)
    ecdf.add_trace(go.Scatter(x=xs, y=np.arange(1, xs.size + 1) / xs.size, mode="lines", name=f"Design {j + 1}",
                              line=dict(color=COLORS[j], width=2.2, shape="hv"),
                              hovertemplate="P(payload ≤ %{x:.3f} kg) = %{y:.3f}<extra></extra>"))
hist.add_vline(x=m_req, line=dict(color="#999", dash="dot"))
ecdf.add_vline(x=m_req, line=dict(color="#999", dash="dot"))
ecdf.add_hline(y=0.05, line=dict(color="#ccc", dash="dot"))
hist.update_layout(**plotly_layout(height=320, barmode="overlay", title=dict(text="Fraction of realizations", font=dict(size=13)),
                                   legend=dict(orientation="h", y=1.08, x=1, xanchor="right")))
hist.update_xaxes(title="payload (kg)")
ecdf.update_layout(**plotly_layout(height=320, title=dict(text="Cumulative distribution", font=dict(size=13)),
                                   legend=dict(orientation="h", y=1.08, x=1, xanchor="right")))
ecdf.update_xaxes(title="payload (kg)")
ecdf.update_yaxes(range=[0, 1])
c1.plotly_chart(hist, width="stretch", config={"displayModeBar": False})
c2.plotly_chart(ecdf, width="stretch", config={"displayModeBar": False})
st.markdown('<div class="wof-note">A spike at zero is the set of realizations that never touch the object or '
            'cannot accept it. The dotted horizontal line marks the 5th percentile.</div>', unsafe_allow_html=True)

st.markdown("## Which uncertainties matter")
labels = {"r": "crank r", "L": "rod L", "h": "offset h", "b": "motor position b", "W": "object width",
          "tau": "motor torque", "k": "pad stiffness", "mu": "friction μ"}
imp_fig = go.Figure()
for j, (_, (*_, imp)) in enumerate(zip(pick, results)):
    keys = list(labels)
    imp_fig.add_trace(go.Bar(y=[labels[k] for k in keys], x=[imp[k] for k in keys], orientation="h",
                             marker_color=COLORS[j], name=f"Design {j + 1}",
                             hovertemplate="%{y}: %{x:.1%}<extra>Design " + str(j + 1) + "</extra>"))
imp_fig.update_layout(**plotly_layout(height=330, barmode="group", legend=dict(orientation="h", y=1.08, x=1, xanchor="right")))
imp_fig.update_xaxes(tickformat=".0%", title="share of squared rank correlation with payload")
imp_fig.update_yaxes(autorange="reversed")
st.plotly_chart(imp_fig, width="stretch", config={"displayModeBar": False})
st.markdown('<div class="wof-note">Screening measure: squared Spearman correlation between each input and the '
            'payload, normalised to sum to 1. It ignores interactions and is not a variance decomposition.</div>',
            unsafe_allow_html=True)

with st.expander("Assumptions behind these distributions"):
    st.markdown(
        "- Every quantity varies **independently and uniformly** within its band. These bands are hypothetical "
        "engineering assumptions, not measured manufacturing tolerances.\n"
        "- Geometry: r ±0.15, L ±0.20, h ±0.20, b ±0.25 mm (scaled by the slider). Object width ±1 mm. "
        "Motor torque ±10 %, pad stiffness ±20 %, object friction uniform 0.25–0.45.\n"
        "- Each realization is evaluated with the reference closing simulation (Model C), including guide and pin "
        "friction, which are not perturbed.\n"
        f"- With {n_real} realizations, the bootstrap standard error of the 5th percentile is typically a few "
        "grams; tail probabilities far below 1/n cannot be resolved.")
    tab = pd.DataFrame([{**{"design": f"Design {j + 1}"}, **r[2]} for j, r in enumerate(results)]).set_index("design")
    st.dataframe(tab.style.format("{:.4f}"), width="stretch")
