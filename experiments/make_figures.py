"""Static figures for the README and docs, read only from experiment outputs.

Usage:  python experiments/make_figures.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wof.config import Design, DesignArrays, Environment, Losses, payload_from_force  # noqa: E402
from wof.io import artifact_dir, load_config, load_json  # noqa: E402
from wof.kinematics import jaw_gap, joint_positions  # noqa: E402
from wof.reference import closing_curve, simulate  # noqa: E402
from wof.viz.style import INK, INK_2, MECH, METHOD_COLORS, NEUTRAL_REF, SHORT, mpl_style, spread  # noqa: E402

plt.rcParams.update(mpl_style())
MAIN = ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)", "Calibrated B* (3 coefficients)",
        "NN (raw)", "NN residual on B*"]


def label_end(ax, x, y, text, color=INK_2, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=color)


def label_ends(ax, items, gap=11.0):
    """Direct end labels, moved apart vertically just enough not to overlap. items: [(x, y, text, color)].
    Call after the axis limits are final."""
    fig = ax.figure
    fig.canvas.draw()
    ys = np.array([ax.transData.transform((x, y))[1] for x, y, _, _ in items]) * 72.0 / fig.dpi
    for (x, y, text, color), y0, y1 in zip(items, ys, spread(ys, gap)):
        ax.annotate(text, (x, y), xytext=(6, y1 - y0), textcoords="offset points", va="center", fontsize=9, color=color,
                    bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none", pad=0.8))  # keeps gridlines out of the text


def draw_mechanism(ax, d: Design, env: Environment, theta: float, title: str, N: float | None = None):
    """Matplotlib twin of wof.viz.mechanism (same kinematics, same drawing conventions)."""
    r, L, h, b, W = d.r, d.L, d.h, d.b, env.W
    jp = joint_positions(theta, r, L, h, b)
    (ox, oy), (px, py), (sx, sy) = jp["O"], jp["P"], jp["S"]
    G = float(jaw_gap(theta, r, L, h, b))
    delta = max(0.0, W - G)
    e = Losses().jaw_height
    yc, H = h + e, 22.0
    rect = lambda x0, x1, y0, y1, **kw: ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, **kw))  # noqa: E731
    ax.plot([-15, b + r + 8], [h, h], color="#c4c4c4", lw=0.8, ls=":")
    arc = np.linspace(env.theta0, env.theta_max, 60)
    ax.plot(b + r * np.cos(arc), r * np.sin(arc), color="#b3c6e0", lw=1, ls=":")
    rect(-9, -3, h - 9, yc + H / 2 + 6, fc="#e6e3dc", ec=MECH["frame"], lw=0.8)
    rect(-3, -delta / 2, yc - H / 2 + 2, yc + H / 2 - 2, fc=MECH["pad"], ec="none")
    rect(-delta / 2, -delta / 2 + W, yc - H / 2, yc + H / 2, fc=MECH["object"], ec=MECH["object_edge"], lw=0.8)
    rect(sx - 15, sx + 15, h - 4, h + 3, fc="#4a4a4a", ec="none")
    rect(sx + 3, sx + 9, h, yc + H / 2 + 6, fc="#e6e3dc", ec=MECH["frame"], lw=0.8)
    rect(min(sx + delta / 2, sx + 3), sx + 3, yc - H / 2 + 2, yc + H / 2 - 2, fc=MECH["pad"], ec="none")
    ax.add_patch(plt.Circle((ox, oy), 7.5, fc="#efefef", ec="#8a8a8a", lw=0.8))
    ax.plot([sx, px], [sy, py], color=MECH["rod"], lw=4, solid_capstyle="round")
    ax.plot([ox, px], [oy, py], color=MECH["crank"], lw=5, solid_capstyle="round")
    ax.scatter([ox, px, sx], [oy, py, sy], s=[60, 40, 40], c="white", edgecolors=INK_2, linewidths=1.5, zorder=5)
    if N and delta > 0:
        ax.annotate("", xy=(sx + delta / 2, yc), xytext=(sx + delta / 2 + 4 + 0.6 * N, yc),
                    arrowprops=dict(arrowstyle="-|>", color=MECH["force"], lw=2))
    ax.set_aspect("equal")
    ax.set_xlim(-14, b + r + 10)
    ax.set_ylim(min(-r - 6, h - 14), max(r + 6, yc + H / 2 + 10))
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, loc="left", color=INK)


def fig_example(cfg, out):
    env = Environment()
    fig = plt.figure(figsize=(11, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1], hspace=0.5, wspace=0.3)
    for row, (name, b) in enumerate([("Design A, b = 117.3 mm", 117.3), ("Design B, b = 115.0 mm", 115.0)]):
        d = Design(20, 60, 0, b)
        a = DesignArrays.single(d, env)
        s = simulate(a)
        m = lambda N: float(payload_from_force(N, env.mu, env.accel))  # noqa: E731
        from wof.analytical import model_A

        NA = float(model_A(a)[0])
        draw_mechanism(fig.add_subplot(gs[row, 0]), d, env, float(s["theta_end"][0]),
                       f"{name}\nideal model {m(NA):.2f} kg · reference {m(s['N'][0]):.2f} kg", N=float(s["N"][0]))
        c = closing_curve(a, 0, Losses(), n=600)
        th = np.rad2deg(c["theta"])
        thc = th[np.argmax(c["G"] <= env.W)]
        mask = (c["theta"] >= np.deg2rad(thc)) & (c["theta"] <= s["theta_end"][0] + 1e-12)
        ax = fig.add_subplot(gs[row, 1])
        ax.plot(th, np.minimum(env.tau / np.abs(c["J"]), env.N_cap), color=METHOD_COLORS["A (ideal)"], ls="--", lw=1.6)
        ax.plot(th[mask], c["N_pad"][mask], color="#257de0", lw=2.2)
        ax.scatter([thc], [NA], color=METHOD_COLORS["A (ideal)"], zorder=5, s=36, edgecolor="white")
        ax.scatter([np.rad2deg(s["theta_end"][0])], [s["N"][0]], color="#257de0", zorder=5, s=36, edgecolor="white")
        ax.set_xlim(128, 156)
        ax.set_ylim(0, 31)
        ax.set_ylabel("force (N)")
        if row == 0:
            ax.set_title("Grip force", loc="left")
            ax.text(129, 27.5, "τ/|dG/dθ|: force A assumes at contact", color=METHOD_COLORS["A (ideal)"], fontsize=8.5)
            ax.text(129, 4, "k·δ: force actually built while closing", color="#257de0", fontsize=8.5)
        else:
            ax.set_xlabel("motor angle θ (°)")
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.plot(th[th >= thc], c["tau_req"][th >= thc] / 1000, color="#257de0", lw=2.2)
        ax2.plot(th[th >= thc], c["tau_req_ideal"][th >= thc] / 1000, color=METHOD_COLORS["B* (quasi-static, frictionless)"],
                 lw=1.5, ls="--")
        ax2.axhline(env.torque_Nm, color="#999", lw=1, ls=":")
        ax2.set_xlim(128, 156)
        ax2.set_ylim(0, 0.32)
        ax2.set_ylabel("torque (N·m)")
        if row == 0:
            ax2.set_title("Torque needed to keep closing", loc="left")
            ax2.text(129, 0.207, "motor torque", fontsize=8.5, color=INK_2)
            ax2.text(129, 0.28, "solid: with friction (C) · dashed: frictionless (B*)", fontsize=8.5, color=INK_2)
        else:
            ax2.set_xlabel("motor angle θ (°)")
    fig.savefig(out / "two_designs.png")
    plt.close(fig)


def fig_central(cfg, out, met):
    s = pd.read_csv(met / "optimization_summary.csv")
    sizes = sorted(s.loc[s["size"] > 0, "size"].unique())
    size = 10000 if 10000 in sizes else sizes[-1]  # quick config trains smaller surrogates
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.32))
    ax = axes[0]
    best = s[s.method == "A (ideal)"].sort_values("budget")
    ax.plot(best.budget, best.best_ref, color=NEUTRAL_REF, ls=":", lw=1.6)
    ends = [(best.budget.iloc[-1], best.best_ref.iloc[-1], "best in pool", NEUTRAL_REF)]
    for m in MAIN:
        g = s[(s.method == m) & ((s["size"] == 0) | ((s["size"] == size) & (s.variant == "ensemble")))].sort_values("budget")
        c = METHOD_COLORS[m]
        ax.fill_between(g.budget, g.ref_sel_lo, g.ref_sel_hi, color=c, alpha=0.13, lw=0)
        ax.plot(g.budget, g.ref_sel, color=c, marker="o", ms=5, mec="white", mew=1)
        ends.append((g.budget.iloc[-1], g.ref_sel.iloc[-1], SHORT[m], INK_2))
    gA = s[s.method == "A (ideal)"].sort_values("budget")
    ax.plot(gA.budget, gA.pred_sel, color=METHOD_COLORS["A (ideal)"], ls="--", lw=1.3)
    ax.annotate("A's own prediction", (gA.budget.iloc[2], gA.pred_sel.iloc[2]), xytext=(-10, 10),
                textcoords="offset points", fontsize=8.5, color=METHOD_COLORS["A (ideal)"], ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("search budget (candidates examined)")
    ax.set_ylabel("reference payload of selected design (kg)")
    ax.set_title("Searching more candidates: reference-evaluated outcome", loc="left")
    ax.set_xlim(best.budget.min() * 0.8, best.budget.max() * 6)
    ax.set_ylim(0, None)
    label_ends(ax, ends)
    # right: regret vs training size at the largest budget
    ax = axes[1]
    top = s.budget.max()
    ends_r = []
    for m in MAIN[3:]:
        g = s[(s.method == m) & (s.variant == "ensemble") & (s.budget == top)].sort_values("size")
        ax.plot(g["size"], g.regret, color=METHOD_COLORS[m], marker="o", ms=5, mec="white")
        ends_r.append((g["size"].iloc[-1], g.regret.iloc[-1], SHORT[m], INK_2))
    for m in MAIN[:3]:
        v = s[(s.method == m) & (s.budget == top)].regret.iloc[0]
        ax.axhline(v, color=METHOD_COLORS[m], ls=":", lw=1.2)
        ax.annotate(SHORT[m], (1.0, v), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                    fontsize=8.5, color=INK_2, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("reference evaluations used for training")
    ax.set_ylabel(f"regret at budget {top:,} (kg)")
    ax.set_title("Learned models: regret vs training data", loc="left")
    ax.set_ylim(-0.06, None)
    ax.set_xlim(None, 6e5)
    label_ends(ax, ends_r)
    fig.savefig(out / "budget_vs_performance.png")
    plt.close(fig)


def fig_accuracy(cfg, out, met):
    pm = pd.read_csv(met / "prediction_metrics.csv")
    s = pd.read_csv(met / "optimization_summary.csv")
    iid = pm[(pm.test == "test_iid") & (pm.stratum == "all") & (pm.train_region == "full")]
    agg = iid.groupby(["model", "size"], as_index=False).MAE.agg(["mean", "std"]).reset_index() \
        if False else iid.groupby(["model", "size"]).MAE.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    learned = ["Calibrated B* (3 coefficients)", "GBDT (raw)", "GBDT (physics)", "NN (raw)", "NN (physics features)",
               "NN residual on B*"]
    ends_a = []
    for m in learned:
        g = agg[agg.model == m].sort_values("size")
        ax.plot(g["size"], g["mean"], color=METHOD_COLORS[m], marker="o", ms=4.5, mec="white")
        ends_a.append((g["size"].iloc[-1], g["mean"].iloc[-1], SHORT[m], INK_2))
    for m in ["A (ideal)", "B* (quasi-static, frictionless)"]:
        v = agg[agg.model == m]["mean"].iloc[0]
        ax.axhline(v, color=METHOD_COLORS[m], ls=":", lw=1.2)
        ends_a.append((1e5, v, SHORT[m] + " (no data)", INK_2))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training examples (reference evaluations)")
    ax.set_ylabel("test MAE (N)")
    ax.set_title("Prediction accuracy (i.i.d. test, mean of 3 seeds)", loc="left")
    ax.set_xlim(80, 6e5)
    label_ends(ax, ends_a)
    ax = axes[1]
    top = s.budget.max()
    sizes = sorted(s.loc[s["size"] > 0, "size"].unique())
    ref_n = 10000 if 10000 in sizes else sizes[-1]
    for m in learned:
        for size in sizes:
            g = s[(s.method == m) & (s["size"] == size) & (s.variant == "ensemble") & (s.budget == top)]
            a = agg[(agg.model == m) & (agg["size"] == size)]
            if len(g) and len(a):
                ax.scatter(a["mean"], g.regret, s=18 + 14 * np.log10(size), color=METHOD_COLORS[m], edgecolor="white", zorder=3,
                           label=SHORT[m] if size == ref_n else None)
    for m in ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)"]:
        a = agg[agg.model == m]["mean"].iloc[0]
        r = s[(s.method == m) & (s.budget == top)].regret.iloc[0]
        ax.scatter(a, r, marker="D", s=50, color=METHOD_COLORS[m], edgecolor="white", zorder=3)
        ax.annotate(SHORT[m], (a, r), xytext=(-6, 6), textcoords="offset points", fontsize=8.5, color=INK_2, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("test MAE (N)")
    ax.set_ylabel(f"regret at budget {top:,} (kg)")
    ax.set_title("Average accuracy vs decision quality", loc="left")
    ax.set_ylim(0, None)
    ax.legend(title="learned (dot size grows with n)", fontsize=8, title_fontsize=8, loc="upper left", frameon=False)
    fig.savefig(out / "accuracy_vs_decisions.png")
    plt.close(fig)


def fig_diagnostic(cfg, out, met):
    rb = pd.read_csv(met / "diagnostic_R_bins.csv")
    co = pd.read_csv(met / "diagnostic_R_collapse.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(wspace=0.28))
    ax = axes[0]
    for m, nm in [("A", "A (ideal)"), ("B", "B (corrected)"), ("B*", "B* (quasi-static, frictionless)")]:
        g = rb[(rb.set == "default") & (rb.model == m)]
        ax.fill_between(g.logR_mid, np.exp(g.q25), np.exp(g.q75), color=METHOD_COLORS[nm], alpha=0.15, lw=0)
        ax.plot(g.logR_mid, np.exp(g.median_log_ratio), color=METHOD_COLORS[nm], label=SHORT[nm],
                ls="--" if m == "B" else "-", lw=2.4 if m == "B" else 1.8, zorder=3 if m == "B" else 2)
    ax.axvline(0, color="#aaa", ls=":", lw=1)
    ax.axhline(1, color="#aaa", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("log R = log(k δ_avail |J_c| / τ)")
    ax.set_ylabel("predicted / reference force")
    ax.set_title("Error vs force ratio R (default conditions)", loc="left")
    ax.legend(loc="upper right", title="median, IQR shaded", title_fontsize=8)
    ax = axes[1]
    for j, (lab, g) in enumerate(co.groupby("k_tercile", sort=False)):
        ax.plot(g.logR_mid, np.exp(g.err), color=["#9dc8f7", "#2370cd", "#0e3d7e"][j], marker="o", ms=3, label=f"{lab} pads")
    ax.axvline(0, color="#aaa", ls=":", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("log R")
    ax.set_ylabel("A / reference force (median)")
    ax.set_title("A's error collapses onto R across stiffness", loc="left")
    ax.legend()
    fig.savefig(out / "diagnostic_R.png")
    plt.close(fig)


def fig_robust(cfg, out, met):
    p = met / "robust_selection_summary.csv"
    if not p.exists():
        return
    r = pd.read_csv(p)
    b = r.budget.max()
    g = r[r.budget == b].sort_values("q05_sel")
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(g))
    ax.barh(y, g.nominal_sel, color="#d9d6cf", height=0.62, label="nominal payload of the pick")
    ax.barh(y, g.q05_sel, color="#257de0", height=0.36, label="5th-percentile payload of the pick")
    ax.errorbar(g.q05_sel, y, xerr=[g.q05_sel - g.q05_lo, g.q05_hi - g.q05_sel], fmt="none", ecolor=INK, lw=1, capsize=2)
    ax.set_yticks(y, g.method)
    ax.set_xlabel("payload (kg), re-evaluated with an independent large Monte Carlo sample")
    ax.set_title(f"Robust selection from {b:,} candidates (mean over pools)", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=2, frameon=False)
    fig.savefig(out / "robust_selection.png")
    plt.close(fig)


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    met = artifact_dir(cfg, "metrics")
    out = artifact_dir(cfg, "figures")
    fig_example(cfg, out)
    fig_central(cfg, out, met)
    fig_accuracy(cfg, out, met)
    fig_diagnostic(cfg, out, met)
    fig_robust(cfg, out, met)
    print("figures written to", out)
    _ = load_json


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    main(ap.parse_args().config)
