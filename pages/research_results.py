"""Page 4: Research Results -- everything here is read from experiment outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wof.config import Design, Environment, Losses
from wof.viz import app_common as ac
from wof.viz.mechanism import mechanism_figure
from wof.viz.style import INK_2, METHOD_COLORS, SHORT, STATUS_COLORS, plotly_layout

ac.page_setup("Research Results")
ac.header("Page 4 · Findings", "Research Results",
          "Every number and figure on this page is read from files written by the experiment scripts in "
          "<code>experiments/</code>, using the full configuration.")

if not ac.has_results():
    ac.box("warn", "No results found. Run <code>python experiments/reproduce_results.py</code>.")
    st.stop()

summ = ac.read_csv("optimization_summary.csv")
pm = ac.read_csv("prediction_metrics.csv")
paired = ac.read_csv("optimization_paired.csv")
diag = ac.read_json("diagnostics.json") or {}
env = Environment()
top = int(summ.budget.max())
CFG = dict(displayModeBar=False)
ML = ["Calibrated B* (3 coefficients)", "GBDT (raw)", "GBDT (physics)", "NN (raw)", "NN (physics features)",
      "NN residual on B*"]
ANALYTIC = ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)"]


def sel(method, size=None, variant=None):
    g = summ[summ.method == method]
    if method in ANALYTIC:
        return g.sort_values("budget")
    return g[(g["size"] == size) & (g.variant == (variant or "ensemble"))].sort_values("budget")


tabs = st.tabs(["Optimization", "Accuracy vs decisions", "Generalization", "Diagnostic R", "Robustness",
                "Failure gallery", "Design space", "Training", "Cost & limits"])

# ============================================================ optimization
with tabs[0]:
    st.markdown("## Decision quality versus search budget")
    size = st.radio("Training examples for learned models", sorted(summ.loc[summ["size"] > 0, "size"].unique()),
                    index=1, horizontal=True, format_func=lambda s: f"{s:,}", key="res_size")
    t = []
    for m in ANALYTIC + ML:
        g = sel(m, size)
        for _, r in g.iterrows():
            t.append({"method": m, "budget": int(r.budget), "reference (kg)": r.ref_sel,
                      "95% CI": f"{r.ref_sel_lo:.3f}–{r.ref_sel_hi:.3f}", "predicted (kg)": r.pred_sel,
                      "regret (kg)": r.regret, "% of best": r.recovered_pct, "P(severe)": r.p_severe,
                      "P(travel-limited)": r.p_travel_limited})
    tdf = pd.DataFrame(t)
    piv = tdf.pivot(index="method", columns="budget", values="reference (kg)").reindex(ANALYTIC + ML)
    best_row = sel("A (ideal)").set_index("budget").best_ref
    piv.loc["best in pool"] = best_row
    piv.index = [SHORT.get(i, i) for i in piv.index]
    st.markdown("**Mean reference payload of the selected design (kg)**")
    st.dataframe(piv.style.format("{:.3f}").background_gradient(axis=None, cmap="Blues"), width="stretch")
    with st.expander("Full table (CIs, regret, overestimation, failure frequencies)"):
        st.dataframe(tdf.style.format(precision=3), hide_index=True, width="stretch")
    if paired is not None:
        st.markdown("**Paired comparisons on identical pools** (difference in selected reference payload, kg)")
        pp = paired[paired.budget.isin([100, 10000, top])].copy()
        pp = pp[pp.a.str.contains(f"n={size} ") | ~pp.a.str.contains("n=")]
        pp["comparison"] = pp.a.str.split(" \\| ").str[0].map(lambda s: SHORT.get(s, s)) + " − " + \
            pp.b.str.split(" \\| ").str[0].map(lambda s: SHORT.get(s, s))
        st.dataframe(pp[["comparison", "budget", "mean_diff", "ci_lo", "ci_hi", "effect_size_dz", "a_better_fraction",
                         "n_pools"]].rename(columns={"mean_diff": "mean diff (kg)", "ci_lo": "CI low", "ci_hi": "CI high",
                                                     "effect_size_dz": "effect size d_z", "a_better_fraction": "share of pools first is better"}
                                            ).style.format(precision=3), hide_index=True, width="stretch")
    sw = ac.read_csv("stiffness_sweep_summary.csv")
    if sw is not None:
        st.markdown("## How pad stiffness changes the failure")
        fig = go.Figure()
        b_sw = sw.budget.max()
        ends = []
        for m in ANALYTIC:
            g = sw[(sw.method == m) & (sw.budget == b_sw)].sort_values("k")
            fig.add_trace(go.Scatter(x=g.k, y=g.recovered_pct, mode="lines+markers", name=SHORT[m],
                                     line=dict(color=METHOD_COLORS[m], width=2.2), marker=dict(size=8),
                                     hovertemplate=SHORT[m] + " k=%{x} N/mm: %{y:.1f}% of best<extra></extra>"))
            ends.append((g.recovered_pct.iloc[-1], SHORT[m]))
        ac.label_line_ends(fig, np.log10(sw.k.max()), ends, gap=6)
        fig.update_layout(**plotly_layout(height=340, showlegend=False, margin=dict(l=60, r=120, t=20, b=50)))
        fig.update_xaxes(type="log", title="pad stiffness k (N/mm)")
        fig.update_yaxes(title=f"% of best (budget {b_sw:,})", range=[0, 105])
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.markdown('<div class="wof-note">Stiffer pads need less travel to build force, so the travel limitation '
                    'Model A ignores binds less often. The failure is a property of the model–physics pair, '
                    'not of optimization alone.</div>', unsafe_allow_html=True)

# ============================================================ accuracy vs decisions
with tabs[1]:
    st.markdown("## Is the most accurate model the best decision maker?")
    iid = pm[(pm.test == "test_iid") & (pm.stratum == "all") & (pm.train_region == "full")]
    agg = iid.groupby(["model", "size"], as_index=False)[["MAE", "RMSE", "spearman"]].mean()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = go.Figure()
        for m in ML:
            g = agg[agg.model == m].sort_values("size")
            fig.add_trace(go.Scatter(x=g["size"], y=g.MAE, mode="lines+markers", name=SHORT[m],
                                     line=dict(color=METHOD_COLORS[m], width=2), marker=dict(size=7),
                                     hovertemplate=SHORT[m] + " n=%{x:,}: MAE %{y:.3f} N<extra></extra>"))
        for m in ANALYTIC:
            v = agg[agg.model == m].MAE.mean()
            fig.add_hline(y=v, line=dict(color=METHOD_COLORS[m], dash="dot", width=1.3))
            fig.add_annotation(x=1, xref="paper", y=np.log10(v), text=SHORT[m], xanchor="right", yshift=8,
                               showarrow=False, font=dict(size=10, color=INK_2))
        fig.update_layout(**plotly_layout(height=380, title=dict(text="Prediction error on i.i.d. test designs", font=dict(size=13)),
                                          legend=dict(orientation="h", y=-0.2)))
        fig.update_xaxes(type="log", title="training examples (reference evaluations)", tickformat=",", dtick=1)
        fig.update_yaxes(type="log", title="mean absolute error (N)")
        st.plotly_chart(fig, width="stretch", config=CFG)
    with c2:
        fig = go.Figure()
        pts = []
        for m in ML:
            for s_ in sorted(summ.loc[summ["size"] > 0, "size"].unique()):
                g = sel(m, s_)
                g = g[g.budget == top]
                a = agg[(agg.model == m) & (agg["size"] == s_)]
                if len(g) and len(a):
                    pts.append((m, s_, float(a.MAE.iloc[0]), float(g.regret.iloc[0])))
        for m in ANALYTIC:
            a = agg[agg.model == m]
            g = sel(m)
            pts.append((m, 0, float(a.MAE.mean()), float(g[g.budget == top].regret.iloc[0])))
        for m, s_, mae, reg in pts:
            fig.add_trace(go.Scatter(x=[mae], y=[reg], mode="markers+text", marker=dict(size=11 if s_ == 0 else 6 + 2 * np.log10(max(s_, 10)),
                                     color=METHOD_COLORS.get(m, "#888"), line=dict(color="white", width=1.5),
                                     symbol="diamond" if s_ == 0 else "circle"),
                                     text=[SHORT[m] if s_ in (0, 1000) else ""], textposition="top center",
                                     textfont=dict(size=10, color=INK_2), showlegend=False,
                                     hovertemplate=f"{SHORT[m]} (n={s_:,})<br>MAE %{{x:.3f}} N<br>regret %{{y:.3f}} kg<extra></extra>"))
        fig.update_layout(**plotly_layout(height=380, title=dict(text=f"Average error vs regret at budget {top:,}", font=dict(size=13))))
        fig.update_xaxes(type="log", title="test MAE (N)")
        fig.update_yaxes(title="mean regret of selected design (kg)", rangemode="tozero")
        st.plotly_chart(fig, width="stretch", config=CFG)
    st.markdown('<div class="wof-note">Right: each point is one method (learned models at 1k, 10k and 100k '
                'training examples; marker size grows with n). Average accuracy measures the whole design space; '
                'regret depends only on the few designs at the top of the predicted ranking.</div>',
                unsafe_allow_html=True)
    st.markdown("### Errors in mechanically sensitive regions (i.i.d. test set)")
    n_show = st.radio("Training examples", sorted(pm.loc[pm["size"] > 0, "size"].unique()), index=4, horizontal=True,
                      format_func=lambda s: f"{s:,}", key="strata_n")
    st_ = pm[(pm.test == "test_iid") & (pm.train_region == "full") & ((pm["size"] == n_show) | (pm["size"] == 0))]
    st_ = st_.groupby(["model", "stratum"], as_index=False).MAE.mean().pivot(index="model", columns="stratum", values="MAE")
    st_ = st_.reindex([m for m in ANALYTIC + ML if m in st_.index])
    st_.index = [SHORT.get(i, i) for i in st_.index]
    st.dataframe(st_.style.format("{:.3f}").background_gradient(axis=1, cmap="Oranges"), width="stretch")
    st.markdown('<div class="wof-note">Mean absolute error (N). Strata are defined from cheap features only, so '
                'an optimizer could know it is in them.</div>', unsafe_allow_html=True)

# ============================================================ generalization
with tabs[2]:
    st.markdown("## Generalization (Experiments A–E)")
    names = {"test_iid": "A · i.i.d. interpolation", "test_extrap_r": "B · crank r beyond training range",
             "test_combo": "C · unseen combination (large r, short L)", "test_env_k": "E1 · stiffer pads (observable)",
             "test_env_tau": "E2 · stronger motors (observable)", "test_hidden_friction": "E3 · more friction (hidden)"}
    gsz = ac.full_config()["learning"]["generalization_train_size"]
    rows = []
    for t, lab in names.items():
        region = {"test_extrap_r": "no_large_r", "test_combo": "no_corner"}.get(t, "full")
        g = pm[(pm.test == t) & (pm.stratum == "all") & (((pm["size"] == gsz) & (pm.train_region == region)) | (pm["size"] == 0))]
        for m, gg in g.groupby("model"):
            rows.append({"experiment": lab, "model": SHORT.get(m, m), "MAE": gg.MAE.mean(), "sd": gg.MAE.std()})
    gen = pd.DataFrame(rows)
    piv = gen.pivot(index="model", columns="experiment", values="MAE")[list(names.values())]
    piv = piv.reindex([SHORT[m] for m in ANALYTIC + ML + ["NN residual on B"] if SHORT[m] in piv.index])
    st.dataframe(piv.style.format("{:.3f}").background_gradient(axis=None, cmap="Oranges"), width="stretch")
    st.markdown(f'<div class="wof-note">Mean absolute error in newtons; learned models trained on {gsz:,} '
                'examples (mean of 3 seeds). B and C are trained with the test region removed. E1 and E2 move '
                'observable inputs outside the training range; E3 changes friction the models cannot observe, so '
                'every model, analytical or learned, is equally blind to it. B and E1/E2 are genuine extrapolation '
                '(outside the training range of one input); C lies outside the training data in the joint (r, L) '
                'space but inside each marginal range.</div>', unsafe_allow_html=True)

# ============================================================ diagnostic R
with tabs[3]:
    st.markdown("## When does the ideal model fail? The force ratio R")
    st.latex(r"R=\frac{F_{travel}}{F_{motor}}=\frac{k\,\delta_{avail}\,|J(\theta_c)|}{\tau}")
    st.markdown(
        f"For R < 1 (and below the force cap), N_A / N_B = 1/R **exactly**: this follows from the definitions of the "
        f"two models (checked numerically: max relative deviation {diag.get('identity_max_rel_dev', float('nan')):.1e}) and is not an "
        "empirical discovery. The empirical questions are how well R predicts errors *relative to the reference "
        "simulation*, and whether it collapses data across different stiffness and torque.")
    rb = ac.read_csv("diagnostic_R_bins.csv")
    co = ac.read_csv("diagnostic_R_collapse.csv")
    c1, c2 = st.columns(2, gap="large")
    if rb is not None:
        fig = go.Figure()
        for m, nm in [("A", "A (ideal)"), ("B", "B (corrected)"), ("B*", "B* (quasi-static, frictionless)")]:
            g = rb[(rb.set == "default") & (rb.model == m)]
            fig.add_trace(go.Scatter(x=np.r_[g.logR_mid, g.logR_mid[::-1]], y=np.exp(np.r_[g.q75, g.q25[::-1]]),
                                     fill="toself", fillcolor=METHOD_COLORS[nm], opacity=0.13, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=g.logR_mid, y=np.exp(g.median_log_ratio), mode="lines", name=SHORT[nm],
                                     line=dict(color=METHOD_COLORS[nm], width=2.2),
                                     hovertemplate=SHORT[nm] + " log R=%{x:.2f}: ratio %{y:.2f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color="#aaa", dash="dot"))
        fig.add_hline(y=1, line=dict(color="#aaa", width=1))
        fig.update_layout(**plotly_layout(height=360, title=dict(text="Prediction / reference vs log R (median, IQR)", font=dict(size=13)),
                                          legend=dict(orientation="h", y=-0.22)))
        fig.update_yaxes(type="log", title="predicted / reference force")
        fig.update_xaxes(title="log R")
        c1.plotly_chart(fig, width="stretch", config=CFG)
    if co is not None:
        fig = go.Figure()
        for j, (lab, g) in enumerate(co.groupby("k_tercile", sort=False)):
            fig.add_trace(go.Scatter(x=g.logR_mid, y=np.exp(g.err), mode="lines+markers", name=f"{lab} pads",
                                     line=dict(color=["#9dc8f7", "#2370cd", "#0e3d7e"][j % 3], width=2), marker=dict(size=5)))
        fig.add_vline(x=0, line=dict(color="#aaa", dash="dot"))
        fig.update_layout(**plotly_layout(height=360, title=dict(text="Model A error collapses onto R across stiffness", font=dict(size=13)),
                                          legend=dict(orientation="h", y=-0.22)))
        fig.update_yaxes(type="log", title="A / reference force (median)")
        fig.update_xaxes(title="log R")
        c2.plotly_chart(fig, width="stretch", config=CFG)
    if "r2" in diag:
        st.markdown("**Variance of log-error explained by cheap dimensionless indicators** (ordinary least squares, "
                    "mixed-condition training set)")
        st.dataframe(pd.DataFrame({"regression": list(diag["r2"]), "R²": list(diag["r2"].values())}
                                  ).style.format({"R²": "{:.3f}"}), hide_index=True, width="stretch")
        st.markdown('<div class="wof-note">Γ = |J(θ_c)| / |J(θ_stop)| measures how much mechanical advantage changes '
                    'during compression, which B ignores; 1/|J_end| and |tan φ| '
                    'measure proximity to toggle and rod obliquity (where friction costs most).</div>',
                    unsafe_allow_html=True)

# ============================================================ robustness
with tabs[4]:
    st.markdown("## Robust design under uncertainty")
    rsum = ac.read_csv("robust_selection_summary.csv")
    racc = ac.read_csv("robust_prediction_metrics.csv")
    conv = ac.read_csv("mc_convergence.csv")
    rmeta = ac.read_json("robust_meta.json") or {}
    if rsum is None:
        st.info("Robustness outputs not found.")
    else:
        b = rsum.budget.max()
        g = rsum[rsum.budget == b].sort_values("q05_sel", ascending=False)
        st.markdown(f"**Selections at budget {b:,}** — re-evaluated with {ac.full_config()['robustness']['n_real_final']:,} "
                    "independent realizations each")
        st.dataframe(g[["method", "pred_q05", "q05_sel", "q05_lo", "q05_hi", "p_success", "nominal_sel",
                        "best_observed_q05", "delta_avail_sel"]].rename(columns={
                            "pred_q05": "predicted q05", "q05_sel": "q05 of pick (kg)", "q05_lo": "CI low",
                            "q05_hi": "CI high", "p_success": f"P(≥ {rmeta.get('m_req', 0.5)} kg)",
                            "nominal_sel": "nominal payload (kg)", "best_observed_q05": "best observed q05",
                            "delta_avail_sel": "δ avail (mm)"}).style.format(precision=3),
                     hide_index=True, width="stretch")
        st.markdown('<div class="wof-note">"Best observed" is the best q05 among all re-evaluated candidates (every '
                    'method\'s pick plus the top 20 of the 256-sample ranking). It is not a verified pool optimum.</div>',
                    unsafe_allow_html=True)
    if racc is not None:
        st.markdown("**Predicting the 5th-percentile payload** (test labels from "
                    f"{ac.full_config()['robustness']['n_real_test']:,} realizations)")
        st.dataframe(racc.groupby("method", as_index=False)[["MAE", "RMSE", "spearman"]].mean().sort_values("MAE")
                     .style.format(precision=4), hide_index=True, width="stretch")
    if conv is not None:
        fig = go.Figure()
        for _, gg in conv.groupby("design"):
            fig.add_trace(go.Scatter(x=gg.n, y=gg.q05_se, mode="lines", line=dict(color="#9dc8f7", width=1.2),
                                     showlegend=False, hovertemplate="n=%{x}: SE %{y:.4f} kg<extra></extra>"))
        med = conv.groupby("n").q05_se.median()
        fig.add_trace(go.Scatter(x=med.index, y=med.values, mode="lines+markers", line=dict(color="#0e3d7e", width=2.4),
                                 name="median over designs"))
        ref_n = med.index.values.astype(float)
        fig.add_trace(go.Scatter(x=ref_n, y=med.values[0] * np.sqrt(ref_n[0] / ref_n), mode="lines",
                                 line=dict(color="#aaa", dash="dot"), name="∝ 1/√n"))
        fig.update_layout(**plotly_layout(height=320, title=dict(text="Monte Carlo convergence: bootstrap SE of the q05 estimate", font=dict(size=13)),
                                          legend=dict(orientation="h", y=-0.25)))
        fig.update_xaxes(type="log", title="realizations per design")
        fig.update_yaxes(type="log", title="standard error (kg)")
        st.plotly_chart(fig, width="stretch", config=CFG)

# ============================================================ failure gallery
with tabs[5]:
    st.markdown("## Failure gallery")
    st.markdown('<div class="wof-note">Genuine selections from the test pools: for each method, the pool where its '
                f'pick at budget {top:,} was most over-predicted.</div>', unsafe_allow_html=True)
    gal = ac.read_json("failure_gallery.json") or []
    for item in gal:
        c1, c2 = st.columns([1.1, 1], gap="large")
        with c1:
            d = Design(item["r"], item["L"], item["h"], item["b"])
            res = ac.evaluate_design(d, env)
            st.plotly_chart(mechanism_figure(d, env, res["theta_end_C"], Losses(), N=res["N_C"], height=280),
                            width="stretch", config=CFG, key=f"gal_{item['method']}")
        with c2:
            st.markdown(f"### {SHORT.get(item['method'], item['method'])}" + (f" · n = {item['size']:,}" if item["size"] else ""))
            st.markdown(ac.stat("Predicted / reference", f"{item['pred_kg']:.3f} / {item['ref_kg']:.3f} kg",
                                f"best in that pool {item['best_kg']:.3f} kg · {item['status']}")
                        + ac.stat("Geometry", f"r {item['r']:.1f} · L {item['L']:.1f} · h {item['h']:.1f} · b {item['b']:.1f} mm",
                                  f"δ available {item['delta_avail']:.2f} mm · |J_c| {item['absJ_c']:.2f} mm/rad"),
                        unsafe_allow_html=True)
            st.markdown(f"**Why:** {item['mechanism']}. Over-prediction above 50 % occurred in "
                        f"{100 * item['share_of_pools_overestimate_gt_50pct']:.0f} % of pools for this method.")
        st.divider()

# ============================================================ design space
with tabs[6]:
    st.markdown("## Design space")
    from wof.features import cheap_features, reference_labels
    from wof.sampling import sample_admissible

    @st.cache_data(show_spinner=False)
    def space(n=6000):
        d, _ = sample_admissible(n, env, 424242)
        f = pd.concat([cheap_features(d), reference_labels(d)], axis=1)
        f["reference payload (kg)"] = ac.to_kg(f.N_ref, env)
        f["ideal / reference"] = f.N_A / np.maximum(f.N_ref, 1e-3)
        f["limiting condition"] = f.ref_status.map(ac.status_name)
        return f

    f = space()
    opts = {"motor position b (mm)": "b", "crank r (mm)": "r", "rod L (mm)": "L", "offset h (mm)": "h",
            "available compression δ (mm)": "delta_avail", "|J| at contact (mm/rad)": "absJ_c", "log R": "log_R",
            "contact angle (rad)": "theta_c", "reference payload (kg)": "reference payload (kg)"}
    c = st.columns(3)
    xa = c[0].selectbox("x axis", list(opts), index=4)
    ya = c[1].selectbox("y axis", list(opts), index=5)
    ca = c[2].selectbox("colour", ["reference payload (kg)", "ideal / reference", "log R", "available compression δ (mm)",
                                   "limiting condition"], index=1)
    fig = go.Figure()
    if ca == "limiting condition":
        for lab, g in f.groupby("limiting condition"):
            fig.add_trace(go.Scattergl(x=g[opts[xa]], y=g[opts[ya]], mode="markers", name=lab,
                                       marker=dict(size=4, color=STATUS_COLORS.get(lab, "#999"), opacity=0.6)))
    else:
        col = {"available compression δ (mm)": "delta_avail", "log R": "log_R"}.get(ca, ca)
        z = np.log10(f[col]) if ca == "ideal / reference" else f[col]
        fig.add_trace(go.Scattergl(x=f[opts[xa]], y=f[opts[ya]], mode="markers",
                                   marker=dict(size=4, color=z, colorscale="Blues" if ca != "ideal / reference" else "OrRd",
                                               cmin=0 if ca == "ideal / reference" else None,
                                               cmax=1 if ca == "ideal / reference" else None,
                                               colorbar=dict(title="log10 A/C" if ca == "ideal / reference" else ca, thickness=12)),
                                   customdata=np.c_[f.r, f.L, f.h, f.b, f["reference payload (kg)"], f.N_A, f.N_ref],
                                   hovertemplate="r %{customdata[0]:.1f}, L %{customdata[1]:.1f}, h %{customdata[2]:.1f}, "
                                                 "b %{customdata[3]:.1f}<br>reference %{customdata[4]:.3f} kg<br>"
                                                 "N_A %{customdata[5]:.1f} N, N_C %{customdata[6]:.1f} N<extra></extra>"))
    fig.update_layout(**plotly_layout(height=480, legend=dict(orientation="h", y=1.05)))
    fig.update_xaxes(title=xa)
    fig.update_yaxes(title=ya)
    ev = st.plotly_chart(fig, width="stretch", config=CFG, on_select="rerun", selection_mode="points")
    pts = (ev or {}).get("selection", {}).get("points", []) if isinstance(ev, dict) else getattr(getattr(ev, "selection", None), "points", [])
    if pts:
        p0 = pts[0]
        idx = int(p0.get("point_index", p0.get("pointIndex", 0)))
        row = f.iloc[idx] if ca != "limiting condition" else None
        if row is not None:
            st.markdown(f"Selected: r {row.r:.2f}, L {row.L:.2f}, h {row.h:.2f}, b {row.b:.2f} mm → reference "
                        f"{row['reference payload (kg)']:.3f} kg, {row['limiting condition']}")
            if st.button("Open in Mechanism Explorer"):
                st.session_state["pending_design"] = {"r": row.r, "L": row.L, "h": row.h, "b": row.b}
                st.switch_page("pages/mechanism_explorer.py")
    st.markdown('<div class="wof-note">6,000 admissible designs at the default operating point. Click a point to '
                'inspect it.</div>', unsafe_allow_html=True)

# ============================================================ training
with tabs[7]:
    st.markdown("## Training and validation curves (seed 0)")
    hist = ac.read_json("training_histories.json") or {}
    keys = sorted({k.split("|")[0] for k in hist})
    c = st.columns(2)
    model = c[0].selectbox("Model", keys)
    sizes = sorted({int(k.split("|")[1]) for k in hist if k.startswith(model + "|") and k.endswith("|full")})
    n = c[1].selectbox("Training examples", sizes, index=len(sizes) // 2, format_func=lambda s: f"{s:,}")
    h = hist.get(f"{model}|{n}|full")
    if h:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h["step"], y=h["train_mse"], name="training (running mean)", line=dict(color="#9dc8f7", width=2)))
        fig.add_trace(go.Scatter(x=h["step"], y=h["val_mse"], name="validation", line=dict(color="#0e3d7e", width=2)))
        fig.update_layout(**plotly_layout(height=340, legend=dict(orientation="h", y=1.08)))
        fig.update_xaxes(title="gradient step")
        fig.update_yaxes(type="log", title="MSE (standardized target)")
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.markdown(f'<div class="wof-note">Early stopping restored the best validation checkpoint '
                    f'(validation MSE {h["best_val_mse"]:.2e}, {h["steps"]:,} steps). Validation data are a '
                    '20 % split of the training subset; test data are never used.</div>', unsafe_allow_html=True)
    hp = ac.read_csv("hparam_sweep.csv")
    if hp is not None:
        with st.expander("Architecture sweep (validation MSE, n = 10,000)"):
            st.dataframe(hp.sort_values(["model", "best_val_mse"]).style.format(precision=4), hide_index=True,
                         width="stretch")

# ============================================================ cost & limits
with tabs[8]:
    st.markdown("## Computational cost")
    uc = ac.read_csv("unit_costs.csv")
    if uc is None:
        st.info("Run `python experiments/diagnostics.py` to measure the cost per design.")
    else:
        uc = uc.sort_values("relative_to_reference")
        uc["method"] = uc.method.map(lambda m: SHORT.get(m, m))
        uc.columns = ["method", "features used (µs)", "one model, incl. features (µs)", "as used here, incl. features (µs)",
                      "as used, relative to C"]
        st.markdown("Per design, on one CPU thread, each step timed on its own. Each model is charged only for the features it "
                    "uses. *As used here* means a 3-seed ensemble for learned models.")
        st.dataframe(uc.style.format(precision=2), hide_index=True, width="stretch", height=35 * (len(uc) + 1) + 3)
        t_pool = float(uc.loc[uc.method == "C (reference)", "one model, incl. features (µs)"].iloc[0]) / 10
        st.markdown(
            f"Scoring a whole pool of 100,000 designs with the reference takes only about {t_pool:.1f} s, less than fitting one "
            "network. So **no learned model is justified by compute for the deterministic problem**, even though networks "
            "that do not need B* are about ten times cheaper per design. The study treats the *number of reference "
            "evaluations* as the scarce resource, standing in for prototypes or expensive simulations. Monte Carlo "
            "robustness multiplies the reference cost by the number of realizations, which is where amortized "
            "surrogates can save evaluations.")
    fit = pm[(pm.test == "test_iid") & (pm.stratum == "all") & (pm.train_region == "full") & pm["size"].isin([1000, 10000, 100000])]
    fit = fit.groupby(["model", "size"]).fit_seconds.mean().unstack().reindex(ML)
    fit.index = [SHORT.get(m, m) for m in fit.index]
    fit.columns = [f"n = {c:,}" for c in fit.columns]
    with st.expander("Fit time per model (s), measured inside the parallel training run, so indicative only"):
        st.dataframe(fit.style.format(precision=1), width="stretch")
    st.markdown("## Limitations")
    st.markdown(
        "- All results are simulations with hypothetical parameters. The reference model C is a more detailed "
        "computation, not physical ground truth; nothing was built or measured.\n"
        "- C still excludes pad non-linearity and viscoelasticity, link and frame compliance, backlash, dynamics and "
        "impact, motor torque–speed behaviour, object rotation or slip, and wear.\n"
        "- The gap between B* and C comes from friction terms *chosen by the author*. A learned residual can only "
        "recover physics that exists in its training labels; with real prototypes, labels would be noisy and scarce.\n"
        "- Uncertainty distributions are assumed independent and uniform; real tolerances are correlated and "
        "process-dependent.\n"
        "- Candidate pools are uniform random samples. A gradient-based or evolutionary optimizer would apply "
        "stronger pressure, likely making exploitation worse, not better.")
