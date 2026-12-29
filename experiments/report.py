"""Generate the result tables of docs/experimental_results.md from experiment outputs.

Every number in the generated tables is read from artifacts/metrics/.  The narrative
around them lives in docs/experimental_results_narrative.md (hand-written, citing these
tables), and the two are concatenated here so the document cannot drift from the data.

Usage:  python experiments/report.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse
import re

import pandas as pd

from wof.io import ROOT, artifact_dir, load_config, load_json, save_json
from wof.viz.style import SHORT

ANALYTIC = ["A (ideal)", "B (corrected)", "B* (quasi-static, frictionless)"]
LEARNED = ["Calibrated B* (3 coefficients)", "GBDT (raw)", "GBDT (physics)", "NN (raw)", "NN (physics features)",
           "NN residual on B*", "NN residual on B"]


def _esc(x) -> str:
    return str(x).replace("|", "\\|")  # a literal | (e.g. |J_c|) would split a Markdown cell


def _cell(v, fmt: str) -> str:
    if isinstance(v, float):
        return "–" if pd.isna(v) else fmt.format(v)
    return _esc(v)


def md(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    cols = [_esc(c) for c in df.columns]
    out = ["| " + " | ".join([_esc(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        out.append("| " + " | ".join([_esc(idx)] + [_cell(v, fmt) for v in row.values]) + " |")
    return "\n".join(out)


def tables(cfg) -> tuple[dict[str, str], dict]:
    met = artifact_dir(cfg, "metrics")
    T, H = {}, {}
    s = pd.read_csv(met / "optimization_summary.csv")
    top = int(s.budget.max())
    sizes = sorted(s.loc[s["size"] > 0, "size"].unique())
    N = 10000 if 10000 in sizes else int(sizes[-1])  # reference training size (quick config trains fewer)

    def pick(m, size):
        g = s[s.method == m]
        return g if m in ANALYTIC else g[(g["size"] == size) & (g.variant == "ensemble")]

    for size in sorted(s.loc[s["size"] > 0, "size"].unique()):
        rows = {}
        for m in ANALYTIC + LEARNED:
            g = pick(m, size).set_index("budget")
            if len(g):
                rows[SHORT[m]] = g.ref_sel
        best = pick("A (ideal)", 0).set_index("budget").best_ref
        rows["best in pool"] = best
        ga = pick("A (ideal)", 0).set_index("budget")
        rows["random pick (expected)"] = ga.ref_sel - ga.gain_over_random  # gain = ref_sel - random_ref
        df = pd.DataFrame(rows).T
        df.columns = [f"{c:,}" for c in df.columns]
        df.index.name = "selected by"
        T[f"opt_ref_{size}"] = md(df)

    # predicted vs reference vs regret at top budget (n = 10k ensembles)
    rows = []
    for m in ANALYTIC + LEARNED:
        g = pick(m, N)
        g = g[g.budget == top]
        if len(g):
            r = g.iloc[0]
            rows.append({"method": SHORT[m], "predicted (kg)": r.pred_sel, "reference (kg)": r.ref_sel,
                         "95% CI": f"{r.ref_sel_lo:.3f}–{r.ref_sel_hi:.3f}", "regret (kg)": r.regret,
                         "% of best": r.recovered_pct, "P(<50% of best)": r.p_severe,
                         "P(travel-limited pick)": r.p_travel_limited})
    T["opt_top"] = md(pd.DataFrame(rows).set_index("method"))
    for m in ANALYTIC:
        g = pick(m, 0).set_index("budget")
        H[f"{SHORT[m]}"] = {int(b): {"pred": g.pred_sel[b], "ref": g.ref_sel[b], "best": g.best_ref[b],
                                     "regret": g.regret[b], "p_travel": g.p_travel_limited[b]} for b in g.index}
    for m in LEARNED:
        for size in sorted(s.loc[s["size"] > 0, "size"].unique()):
            g = pick(m, size).set_index("budget")
            if len(g):
                H[f"{SHORT[m]}|{size}"] = {int(b): {"pred": g.pred_sel[b], "ref": g.ref_sel[b], "regret": g.regret[b]}
                                           for b in g.index}
    # LCB vs plain ensemble vs single seed
    rows = []
    for m in LEARNED[1:]:  # all but the calibrated B*, whose tuned λ is 0 at every size
        for size in sizes:
            g = s[(s.method == m) & (s["size"] == size) & (s.budget == top)]
            single = g[g.variant.str.startswith("seed")].ref_sel.mean()
            ens = g[g.variant == "ensemble"].ref_sel
            lcb = g[g.variant == "ensemble LCB"].ref_sel
            lam_v = load_json(met / "optimization_meta.json")["chosen_lambda"].get(f"{m}|{size}", 0.0)
            ens_v = ens.iloc[0] if len(ens) else float("nan")
            # λ = 0 chosen on validation pools: the LCB is the plain ensemble, so no separate record exists
            rows.append({"model": f"{SHORT[m]} (n={size:,})", "single model (mean of 3)": single,
                         "3-seed ensemble": ens_v, "tuned λ": f"{lam_v:g}",
                         "ensemble LCB": lcb.iloc[0] if len(lcb) else ens_v})
    T["lcb"] = md(pd.DataFrame(rows).set_index("model"))
    lam = load_json(met / "optimization_meta.json")["chosen_lambda"]
    T["lambda"] = ", ".join(f"{k.split('|')[0]} n={k.split('|')[1]}: λ={v:g}" for k, v in lam.items())

    pp = pd.read_csv(met / "optimization_paired.csv")
    keep = pp[pp.budget.isin([100, 10000, top]) & (pp.a.str.contains(f"n={N} |", regex=False) | ~pp.a.str.contains("n="))].copy()
    keep["comparison"] = keep.a.str.split(" \\| ").str[0].map(SHORT) + " − " + keep.b.str.split(" \\| ").str[0].map(SHORT)
    keep["budget"] = keep.budget.map("{:,}".format)
    keep = keep[["comparison", "budget", "mean_diff", "ci_lo", "ci_hi", "effect_size_dz", "a_better_fraction"]]
    T["paired"] = md(keep.set_index("comparison"))

    sw = pd.read_csv(met / "stiffness_sweep_summary.csv")
    bsw = sw.budget.max()
    piv = sw[sw.budget == bsw].pivot(index="method", columns="k", values="recovered_pct")
    piv.index = [SHORT[i] for i in piv.index]
    piv.columns = [f"k={c:g}" for c in piv.columns]
    piv.index.name = f"% of best (budget {bsw:,})"
    T["stiffness"] = md(piv, "{:.1f}")

    pm = pd.read_csv(met / "prediction_metrics.csv")
    iid = pm[(pm.test == "test_iid") & (pm.stratum == "all") & (pm.train_region == "full")]
    piv = iid[iid["size"] > 0].groupby(["model", "size"]).MAE.mean().unstack()
    piv = piv.reindex([m for m in LEARNED if m in piv.index])
    piv.index = [SHORT[i] for i in piv.index]
    piv.columns = [f"{c:,}" for c in piv.columns]
    piv.index.name = "MAE (N) vs n"
    T["eff"] = md(piv)
    a = iid[iid["size"] == 0].groupby("model").MAE.mean()
    T["eff_analytic"] = ", ".join(f"{SHORT[m]} {a[m]:.3f} N" for m in ANALYTIC)
    gsz = cfg["learning"]["generalization_train_size"]
    rows = []
    for t, reg, lab in [("test_iid", "full", "A i.i.d."), ("test_extrap_r", "no_large_r", "B r>26"),
                        ("test_combo", "no_corner", "C r>24 & L<60"), ("test_env_k", "full", "E1 stiffer"),
                        ("test_env_tau", "full", "E2 stronger"), ("test_hidden_friction", "full", "E3 hidden friction")]:
        g = pm[(pm.test == t) & (pm.stratum == "all") & (((pm["size"] == gsz) & (pm.train_region == reg)) | (pm["size"] == 0))]
        rows.append(g.groupby("model").MAE.mean().rename(lab))
    gen = pd.concat(rows, axis=1).reindex(ANALYTIC + LEARNED)
    gen.index = [SHORT[i] for i in gen.index]
    gen.index.name = f"MAE (N), n={gsz:,}"
    T["gen"] = md(gen)
    st = pm[(pm.test == "test_iid") & (pm.train_region == "full") & ((pm["size"] == N) | (pm["size"] == 0))]
    sp = st.groupby(["model", "stratum"]).MAE.mean().unstack().reindex(ANALYTIC + LEARNED)
    sp.index = [SHORT[i] for i in sp.index]
    sp = sp[[c for c in sp.columns if c != "all"] + ["all"]]
    sp.index.name = f"MAE (N), n={N:,}"
    T["strata"] = md(sp)
    fit = iid[iid["size"].isin(sizes)].groupby(["model", "size"]).fit_seconds.mean().unstack().reindex(LEARNED)
    fit.index = [SHORT[i] for i in fit.index]
    fit.columns = [f"n={c:,}" for c in fit.columns]
    fit.index.name = "fit time per model (s)"
    T["fit"] = md(fit, "{:.1f}")
    uc = pd.read_csv(met / "unit_costs.csv").sort_values("relative_to_reference").set_index("method")
    H["unit_costs"] = uc.to_dict("index")
    uc.index = [SHORT.get(i, i) for i in uc.index]
    uc.index.name = "µs per design"
    uc.columns = ["features used", "one model, incl. features", "as used here, incl. features", "as used, relative to C"]
    T["unit_costs"] = md(uc, "{:.2f}")

    be = pd.read_csv(met / "b_pick_errors.csv")
    be.index = pd.Index([f"{b:,}" for b in be.pop("budget")], name="budget")
    be.columns = ["lever error (N)", "friction error (N)", "total error (N)", "picks whose lever grows (%)"]
    T["b_errors"] = md(be, "{:.2f}")
    ct = pd.read_csv(met / "cap_ties.csv").set_index("method")
    ct.index = [SHORT[i] for i in ct.index]
    at = {c: f"picks at cap, budget {int(c.rsplit('_', 1)[1]):,} (%)" for c in ct.columns if c.startswith("pct_")}
    ct = ct.rename(columns={"tied_per_pool": "tied designs per pool", "tied_mean_kg": "their mean reference payload (kg)",
                            "tied_best_kg": "best of them (kg)", **at})
    T["cap_ties"] = md(ct.T.rename_axis("designs predicted at the force cap"), "{:.2f}")

    if (met / "robust_selection_summary.csv").exists():
        rs = pd.read_csv(met / "robust_selection_summary.csv")
        rows = []
        for (m, b), g in rs.groupby(["method", "budget"], sort=False):
            rows.append({"method": m, "budget": b, "q05 of pick (kg)": g.q05_sel.iloc[0],
                         "95% CI": f"{g.q05_lo.iloc[0]:.3f}–{g.q05_hi.iloc[0]:.3f}",
                         "P(success)": g.p_success.iloc[0], "nominal (kg)": g.nominal_sel.iloc[0],
                         "regret vs best observed": g.regret_vs_best_observed.iloc[0]})
        rdf = pd.DataFrame(rows)
        T["robust_sel"] = md(rdf[rdf.budget == rdf.budget.max()].drop(columns="budget").set_index("method"))
        ra = pd.read_csv(met / "robust_prediction_metrics.csv").groupby("method")[["MAE", "RMSE", "spearman"]].mean()
        ra.index.name = "q05 estimator"
        T["robust_acc"] = md(ra.sort_values("MAE"), "{:.4f}")
        conv = pd.read_csv(met / "mc_convergence.csv")
        cm = conv.groupby("n").q05_se.median()
        T["mc_conv"] = md(cm.to_frame("median SE of q05 (kg)").rename_axis("realizations"), "{:.4f}")
        H["robust_meta"] = load_json(met / "robust_meta.json")
    if (met / "diagnostics.json").exists():
        d = load_json(met / "diagnostics.json")
        H["diagnostics"] = d
        T["r2"] = md(pd.DataFrame({"R²": d["r2"]}).rename_axis("regression"))
    H["dataset_manifest"] = load_json(met / "dataset_manifest.json")
    return T, H


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    T, H = tables(cfg)
    save_json(H, artifact_dir(cfg, "metrics") / "headline.json")
    narrative = (ROOT / "docs" / "experimental_results_narrative.md").read_text()
    for k, v in T.items():
        narrative = narrative.replace("{{" + k + "}}", v)
    missing = re.findall(r"\{\{\w+\}\}", narrative)
    if missing and cfg["_name"] == "full":
        raise SystemExit(f"no table was generated for {missing}")
    for tag in missing:  # e.g. training sizes that the quick configuration does not use
        narrative = narrative.replace(tag, "*(not part of this configuration)*")
    # Only the full run may overwrite the published document; other configs (quick) get their own copy,
    # whose prose (written for the full run) will not match their numbers.
    dest = ROOT / "docs" / "experimental_results.md" if cfg["_name"] == "full" else \
        artifact_dir(cfg, "metrics").parent / "experimental_results.md"
    dest.write_text(f"<!-- Generated by experiments/report.py ({cfg['_name']} config). Edit the narrative file, "
                    "not this one. -->\n" + narrative)
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    main(ap.parse_args().config)
