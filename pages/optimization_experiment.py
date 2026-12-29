"""Page 2: Optimization Experiment -- does searching harder find better designs?"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wof.config import Environment
from wof.features import LABEL, cheap_features, reference_labels
from wof.optimization import select_prefix_argmax
from wof.sampling import sample_admissible
from wof.surrogates import ZOO, Surrogate
from wof.viz import app_common as ac
from wof.viz.style import METHOD_COLORS, NEUTRAL_REF, SHORT, plotly_layout

ac.page_setup("Optimization Experiment")
ac.header("Page 2 · Decisions", "Optimization Experiment",
          "Each method ranks the same candidate mechanisms by its own prediction and picks its favourite. The "
          "pick is then scored by the reference simulation. Searching more candidates gives every method more "
          "chances to find a good design, and more chances to find a design its model gets wrong.")

ANALYTIC = {"A (ideal)": "N_A", "B (corrected)": "N_B", "B* (quasi-static, frictionless)": "N_Bstar"}
LEARNED = ["Calibrated B* (3 coefficients)", "GBDT (physics)", "NN (raw)", "NN (physics features)", "NN residual on B*"]
DEFAULT_SHOW = ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)", "Calibrated B* (3 coefficients)",
                "NN (raw)", "NN residual on B*"]
cfg = ac.full_config()
S = int(cfg["seed"])

# ------------------------------------------------------------------ aggregate result
st.markdown("## Aggregate result")
summ = ac.read_csv("optimization_summary.csv")
if summ is None:
    ac.box("warn", "No experiment results found. Run <code>python experiments/reproduce_results.py</code> first; "
           "the interactive experiment below still works.")
else:
    meta = ac.read_json("optimization_meta.json") or {}
    c1, c2 = st.columns([3, 1])
    with c2:
        size = st.radio("Surrogate training examples", sorted(s for s in summ["size"].unique() if s > 0),
                        index=1, format_func=lambda s: f"{s:,}", key="agg_size")
        show = st.multiselect("Methods", list(ANALYTIC) + LEARNED, DEFAULT_SHOW, key="agg_methods",
                              format_func=lambda m: SHORT.get(m, m))
        show_pred = st.toggle("Show predictions (dashed)", value=False, help="Dashed lines: what each method predicted for its own pick.")
        st.markdown(f'<div class="wof-note">{meta.get("n_test_pools", "?")} independent pools of '
                    f'{meta.get("pool_size", 0):,} admissible designs at the default operating point. Lines: mean '
                    'reference payload of the selected design; bands: 95 % bootstrap CI over pools. Learned models '
                    'are 3-seed ensembles; analytical models need no training data.</div>', unsafe_allow_html=True)
    with c1:
        fig = go.Figure()
        best = summ[(summ.method == "A (ideal)")].sort_values("budget")
        ends = [(best.best_ref.iloc[-1], "best in pool")]
        fig.add_trace(go.Scatter(x=best.budget, y=best.best_ref, name="best in pool", mode="lines",
                                 line=dict(color=NEUTRAL_REF, width=1.6, dash="dot"),
                                 hovertemplate="best available: %{y:.3f} kg<extra></extra>"))
        for m in show:
            g = summ[(summ.method == m) & (summ["size"] == (0 if m in ANALYTIC else size)) &
                     (summ.variant == ("-" if m in ANALYTIC else "ensemble"))].sort_values("budget")
            if g.empty:
                continue
            col = METHOD_COLORS.get(m, "#888")
            fig.add_trace(go.Scatter(x=np.r_[g.budget, g.budget[::-1]], y=np.r_[g.ref_sel_hi, g.ref_sel_lo[::-1]],
                                     fill="toself", fillcolor=col, opacity=0.12, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=g.budget, y=g.ref_sel, name=SHORT.get(m, m), mode="lines+markers",
                                     line=dict(color=col, width=2.2), marker=dict(size=8, line=dict(color="white", width=1.5)),
                                     hovertemplate=SHORT.get(m, m) + ": %{y:.3f} kg<extra></extra>"))
            ends.append((g.ref_sel.iloc[-1], SHORT.get(m, m)))
            if show_pred:
                fig.add_trace(go.Scatter(x=g.budget, y=g.pred_sel, mode="lines", showlegend=False,
                                         line=dict(color=col, width=1.4, dash="dash"),
                                         hovertemplate=SHORT.get(m, m) + " predicted: %{y:.3f} kg<extra></extra>"))
        ac.label_line_ends(fig, np.log10(best.budget.max()), ends, gap=0.05 * best.best_ref.max())
        lay = plotly_layout(height=440, hovermode="x unified", showlegend=False, margin=dict(l=60, r=130, t=20, b=50))
        fig.update_layout(**lay)
        ticks = sorted(summ.budget.unique())
        fig.update_xaxes(type="log", title="search budget (candidates examined)", tickvals=ticks,
                         ticktext=[f"{t:,}" for t in ticks])
        fig.update_yaxes(title="reference payload of selected design (kg)", rangemode="tozero")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with st.expander("Table: aggregate decision quality"):
        t = summ[((summ["size"] == 0) | ((summ["size"] == size) & (summ.variant == "ensemble"))) & summ.method.isin(show)]
        t = t[["method", "budget", "pred_sel", "ref_sel", "best_ref", "regret", "recovered_pct", "p_severe",
               "p_travel_limited"]].rename(columns={
                   "pred_sel": "predicted (kg)", "ref_sel": "reference (kg)", "best_ref": "best (kg)",
                   "regret": "regret (kg)", "recovered_pct": "% of best", "p_severe": "P(<50% of best)",
                   "p_travel_limited": "P(travel-limited pick)"})
        st.dataframe(t.style.format(precision=3), width="stretch", hide_index=True)

    box_txt = ("<b>Why more search can hurt.</b> A prediction is truth plus error. Picking the maximum of many "
               "predictions favours candidates whose error happens to be large and positive: the more candidates, "
               "the more extreme the error of the winner. When the error is <i>systematic</i>, as with Model A "
               "ignoring the pad compression needed to build force, the winner is reliably a design where the "
               "model is most wrong, and its reference payload <i>falls</i> as the budget grows.")
    ac.box("ok", box_txt)

# ------------------------------------------------------------------ live single experiment
st.markdown("## Run one experiment")
st.markdown('<div class="wof-note">A single pool is one draw. Use it to inspect individual decisions, not to '
            'judge methods; the aggregate above does that.</div>', unsafe_allow_html=True)
cc = st.columns([1, 1, 1, 1, 1.3])
pool_no = cc[0].number_input("Pool number", 0, 999, 0, 1, help="Pools 0-99 at default conditions reproduce the "
                             "test pools of the aggregate experiment exactly.")
budget = cc[1].select_slider("Search budget", [10, 100, 1000, 10000, 100000], value=10000)
k = cc[2].select_slider("Pad stiffness k (N/mm)", [6.0, 8.0, 12.0, 16.0, 24.0, 48.0, 120.0], value=12.0)
tq = cc[3].select_slider("Motor torque (N·m)", [0.12, 0.16, 0.20, 0.24, 0.28], value=0.20)
size_live = cc[4].radio("Surrogate training examples", [1000, 10000, 100000], index=1, horizontal=True,
                        format_func=lambda s: f"{s:,}")
env = Environment(k=k, torque_Nm=tq)
ranges = cfg["training_env_ranges"]
if not (ranges["k_log"][0] <= k <= ranges["k_log"][1]):
    ac.box("warn", f"k = {k:g} N/mm is outside the surrogates' training range "
           f"({ranges['k_log'][0]:g}-{ranges['k_log'][1]:g} N/mm): learned models are extrapolating here.")


@st.cache_data(show_spinner="Generating and simulating the candidate pool...", max_entries=6)
def pool(pool_no: int, n: int, k: float, tq: float):
    e = Environment(k=k, torque_Nm=tq)
    d, _ = sample_admissible(cfg["optimization"]["pool_size"], e, S + 50000 + pool_no)
    d = d.subset(np.arange(n))  # nested budgets, as in the experiment; drawing only n designs would give others
    t0 = time.perf_counter()
    f = cheap_features(d)
    t1 = time.perf_counter()
    lab = reference_labels(d)
    t2 = time.perf_counter()
    f[LABEL] = lab[LABEL].to_numpy()
    f["ref_status"] = lab["ref_status"].to_numpy()
    return f, t1 - t0, t2 - t1


@st.cache_resource(show_spinner="Loading surrogates...")
def surrogates(size: int):
    out = {}
    for name in LEARNED:
        spec = ZOO[name]
        if spec.family == "mlp":
            slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("*", "star")
            paths = [ac.MODELS / f"{slug}__n{size}__s{s}" for s in cfg["learning"]["seeds"]]
            if all(p.with_suffix(".pt").exists() for p in paths):
                out[name] = [Surrogate.load(p) for p in paths]
        else:
            if spec.family == "gbdt" and size > 10000:
                continue  # refitting three 100k-sample GBDTs is too slow for a live page; see the aggregate results
            tr = training_table()
            ms = []
            for s in cfg["learning"]["seeds"]:
                perm = np.random.default_rng(1000 + s).permutation(len(tr))
                ms.append(Surrogate(spec).fit(tr.iloc[perm[:size]].reset_index(drop=True), seed=s))
            out[name] = ms
    return out


@st.cache_data(show_spinner="Regenerating the training set (deterministic)...")
def training_table() -> pd.DataFrame:
    from wof.features import design_frame
    from wof.io import data_dir
    from wof.setup import env_ranges, environment

    p = data_dir(cfg) / "train.parquet"
    if p.exists():
        return pd.read_parquet(p)
    d, _ = sample_admissible(cfg["datasets"]["n_train"], environment(cfg), S + 1, env_ranges=env_ranges(cfg))
    return design_frame(d)


f, t_feat, t_ref = pool(int(pool_no), int(budget), float(k), float(tq))
models = surrogates(int(size_live))
preds = {m: f[c].to_numpy() for m, c in ANALYTIC.items()}
for name, ms in models.items():
    preds[name] = np.mean([m.predict(f) for m in ms], axis=0)
ref = ac.to_kg(f[LABEL].to_numpy(), env)
best_i = int(np.argmax(ref))
rows = []
for m, p in preds.items():
    i = select_prefix_argmax(p, [len(p)])[len(p)]
    rows.append({"method": m, "index": i, "predicted (kg)": float(ac.to_kg(p[i], env)), "reference (kg)": float(ref[i]),
                 "overestimate (kg)": round(float(ac.to_kg(p[i], env) - ref[i]), 3) + 0.0, "regret (kg)": float(ref[best_i] - ref[i]),
                 "limiting condition": ac.status_name(f["ref_status"].iloc[i]),
                 "r": f.r.iloc[i], "L": f.L.iloc[i], "h": f.h.iloc[i], "b": f.b.iloc[i],
                 "δ avail (mm)": f.delta_avail.iloc[i]})
tab = pd.DataFrame(rows)
st.markdown(f'<div class="wof-note">Best reference payload in this pool: <b>{ref[best_i]:.3f} kg</b> '
            f'(candidate {best_i}). Reference simulation of {budget:,} designs: {t_ref:.2f} s; cheap features '
            f'including B*: {t_feat:.2f} s.</div>', unsafe_allow_html=True)
st.dataframe(tab.drop(columns=["index"]).style.format(precision=3).background_gradient(
    subset=["regret (kg)"], cmap="Reds", vmin=0), width="stretch", hide_index=True)

c1, c2 = st.columns([2.2, 1], gap="large")
with c2:
    focus = st.selectbox("Inspect a method", list(preds), index=0, format_func=lambda m: SHORT.get(m, m))
    r_ = tab.set_index("method").loc[focus]
    lim = r_["limiting condition"]
    st.markdown(ac.stat("Predicted", f"{r_['predicted (kg)']:.3f} kg")
                + ac.stat("Reference", f"{r_['reference (kg)']:.3f} kg", lim)
                + ac.stat("Regret", f"{r_['regret (kg)']:.3f} kg"), unsafe_allow_html=True)
    st.markdown(f'<div class="wof-note">{ac.LIMIT_EXPLANATION.get(lim, "")}</div>', unsafe_allow_html=True)
    if st.button("Open this design in the Mechanism Explorer", width="stretch"):
        st.session_state["pending_design"] = {k_: float(r_[k_]) for k_ in ("r", "L", "h", "b")}
        st.switch_page("pages/mechanism_explorer.py")
with c1:
    p = ac.to_kg(preds[focus], env)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(p), min(len(p), 4000), replace=False)
    i_sel = int(r_["index"])
    fig = go.Figure()
    lim_hi = float(max(p.max(), ref.max())) * 1.05
    fig.add_trace(go.Scatter(x=[0, lim_hi], y=[0, lim_hi], mode="lines", line=dict(color="#cfcfcf", dash="dot"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scattergl(x=p[sub], y=ref[sub], mode="markers", name="candidates",
                               marker=dict(size=4, color=METHOD_COLORS.get(focus, "#888"), opacity=0.35),
                               hovertemplate="predicted %{x:.3f} kg<br>reference %{y:.3f} kg<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p[i_sel]], y=[ref[i_sel]], mode="markers+text", name="selected",
                             marker=dict(size=14, color=METHOD_COLORS.get(focus, "#888"), line=dict(color="#191919", width=2)),
                             text=["selected"], textposition="middle left", hovertemplate="selected<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p[best_i]], y=[ref[best_i]], mode="markers+text", name="best in pool",
                             marker=dict(size=12, symbol="diamond", color="white", line=dict(color="#191919", width=2)),
                             text=["best"], textposition="middle right", hovertemplate="best in pool<extra></extra>"))
    fig.update_layout(**plotly_layout(height=420, showlegend=False, margin=dict(l=60, r=20, t=30, b=50),
                                      title=dict(text=f"{SHORT.get(focus, focus)}: prediction vs reference "
                                                 f"({len(sub):,} of {len(p):,} candidates shown)", font=dict(size=13))))
    fig.update_xaxes(title="predicted payload (kg)", range=[0, lim_hi])
    fig.update_yaxes(title="reference payload (kg)", range=[0, lim_hi])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="wof-note">Points below the dotted diagonal are over-predicted. The optimizer always '
                'takes the right-most point; if the right edge of the cloud is made of over-predicted designs, '
                'searching harder lands on them.</div>', unsafe_allow_html=True)
