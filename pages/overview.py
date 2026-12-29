"""Overview: the question, the mechanism, and the headline result in one screen."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wof.config import Design, Environment, Losses
from wof.viz import app_common as ac
from wof.viz.mechanism import mechanism_figure
from wof.viz.style import METHOD_COLORS, NEUTRAL_REF, SHORT, plotly_layout

ac.page_setup("Overview")
ac.header("Computational engineering study", "When Optimization Fails",
          "If an optimizer searches more designs using an imperfect model, does it find better mechanisms or "
          "better <i>mistakes</i>? This study uses a slider-crank robotic gripper whose physics can be written "
          "down exactly, so every recommendation can be checked against a more detailed simulation.")

env = Environment()
c1, c2 = st.columns([1.15, 1], gap="large")
with c1:
    st.markdown("### Two grippers, one millimetre of motor position apart")
    rows = []
    for name, b in [("Design A", 117.3), ("Design B", 115.0)]:
        r = ac.evaluate_design(Design(20, 60, 0, b), env)
        rows.append({"design": name, "motor position b (mm)": b,
                     "ideal model (kg)": float(ac.to_kg(r["N_A"], env)),
                     "frictionless closing B* (kg)": float(ac.to_kg(r["N_Bstar"], env)),
                     "reference C (kg)": float(ac.to_kg(r["N_C"], env)),
                     "compression available (mm)": r["delta_avail"],
                     "limit": ac.status_name(r["status_C"])})
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, width="stretch")
    ratio = rows[1]["reference C (kg)"] / max(rows[0]["reference C (kg)"], 1e-9)
    st.markdown(
        '<div class="wof-lede">The ideal virtual-work model prefers <b>A</b>: it touches the object close to '
        'toggle, where the mechanical advantage is large. But force comes from squeezing the pads, and A can '
        f'compress them by only {rows[0]["compression available (mm)"]:.2f} mm before its motor travel ends. '
        '<b>B</b> has less mechanical advantage at contact but room to compress. The reference simulation '
        f'reverses the ranking: B holds {ratio:.1f} times as much as A.</div>',
        unsafe_allow_html=True)
with c2:
    st.plotly_chart(mechanism_figure(Design(20, 60, 0, 117.3), env, env.theta_max, Losses(), N=2.7, height=330),
                    width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="wof-note">Design A at its maximum motor angle: the jaw has barely reached the '
                'object.</div>', unsafe_allow_html=True)

summ = ac.read_csv("optimization_summary.csv")
st.markdown("### What happens when an optimizer searches more designs")
if summ is None:
    ac.box("warn", "Experiment outputs not found. Run <code>python experiments/reproduce_results.py</code>.")
else:
    fig = go.Figure()
    best = summ[summ.method == "A (ideal)"].sort_values("budget")
    fig.add_trace(go.Scatter(x=best.budget, y=best.best_ref, mode="lines", line=dict(color=NEUTRAL_REF, dash="dot", width=1.6),
                             name="best in pool", hovertemplate="best available %{y:.3f} kg<extra></extra>"))
    ends = [(best.best_ref.iloc[-1], "best in pool")]
    for m in ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)"]:
        g = summ[(summ.method == m)].sort_values("budget")
        col = METHOD_COLORS[m]
        fig.add_trace(go.Scatter(x=g.budget, y=g.pred_sel, mode="lines", line=dict(color=col, width=1.4, dash="dash"),
                                 showlegend=False, hovertemplate=SHORT[m] + " predicted %{y:.3f} kg<extra></extra>"))
        fig.add_trace(go.Scatter(x=g.budget, y=g.ref_sel, mode="lines+markers", line=dict(color=col, width=2.4),
                                 marker=dict(size=8, line=dict(color="white", width=1.5)), name=SHORT[m],
                                 hovertemplate=SHORT[m] + " reference %{y:.3f} kg<extra></extra>"))
        ends.append((g.ref_sel.iloc[-1], SHORT[m]))
    ac.label_line_ends(fig, np.log10(best.budget.max()), ends, gap=0.05 * best.best_ref.max())
    fig.update_layout(**plotly_layout(height=380, showlegend=False, hovermode="x unified",
                                      margin=dict(l=60, r=120, t=10, b=50)))
    fig.update_xaxes(type="log", title="search budget (candidates examined)", tickformat=",", dtick=1)
    fig.update_yaxes(title="payload (kg)", rangemode="tozero")
    a, b = st.columns([2.2, 1], gap="large")
    a.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    A = summ[summ.method == "A (ideal)"].set_index("budget")
    lo, hi = A.index.min(), A.index.max()
    b.markdown(
        ac.stat(f"Model A at {lo:,} → {hi:,} candidates", f"{A.ref_sel[lo]:.2f} → {A.ref_sel[hi]:.2f} kg",
                f"while its own prediction rose {A.pred_sel[lo]:.2f} → {A.pred_sel[hi]:.2f} kg")
        + ac.stat("Best design available", f"{A.best_ref[lo]:.2f} → {A.best_ref[hi]:.2f} kg", "same pools"),
        unsafe_allow_html=True)
    b.markdown('<div class="wof-note">Solid: reference payload of the design each model selects. Dashed: what '
               'that model predicted for its own pick. The gap is the optimizer exploiting model error. '
               'Learned surrogates are compared on the Optimization Experiment page.</div>', unsafe_allow_html=True)

st.markdown("### Explore")
cols = st.columns(4)
for col, (page, title, txt) in zip(cols, [
    ("pages/mechanism_explorer.py", "Mechanism Explorer", "Move the linkage and watch where force is lost."),
    ("pages/optimization_experiment.py", "Optimization Experiment", "Compare design-selection methods on the same pools."),
    ("pages/robustness_explorer.py", "Robustness Explorer", "Tolerances, object variation and the 5th percentile."),
    ("pages/research_results.py", "Research Results", "Prediction accuracy, generalization, failures, limits."),
]):
    with col:
        st.page_link(page, label=title)
        st.markdown(f'<div class="wof-note">{txt}</div>', unsafe_allow_html=True)

st.markdown('<div class="wof-note" style="margin-top:1.5rem">All results come from simulation with hypothetical '
            'parameters. The reference model is a more detailed computation, not physical ground truth.</div>',
            unsafe_allow_html=True)
