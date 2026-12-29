"""Model-failure diagnostics (Section 11 of the brief) and curated examples.

Part 1  The force ratio R = k delta_avail |J_c| / tau = N_travel / N_torque.
        Below the force cap and for R < 1, N_A / N_B = 1 / R *exactly*: this
        is an algebraic identity of the two models, not an empirical finding.
        The empirical questions are how A's and B's errors relative to the
        reference C depend on R, whether R collapses data across stiffness and
        torque, and which additional cheap dimensionless quantities explain
        the remaining error.
Part 2  What goes wrong at the picks: the two parts of B's error, and ties at the force cap.
Part 3  Cost per design of every method, timed on its own on one CPU thread.
Part 4  Presets and a failure gallery drawn from the actual experiment records.

Usage:  python experiments/diagnostics.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from optimization_budget import ANALYTIC, load_models
from threadpoolctl import threadpool_limits

from wof.config import payload_from_force
from wof.features import RAW, arrays_from_frame, cheap_features, reference_labels
from wof.io import artifact_dir, data_dir, load_config, save_json
from wof.mechanics import STATUS_NAMES
from wof.sampling import sample_admissible
from wof.setup import environment


def ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return float(1 - res.var() / y.var())


def r_analysis(cfg) -> dict:
    out = artifact_dir(cfg, "metrics")
    tr = pd.read_parquet(data_dir(cfg) / "train.parquet")  # mixed k, tau, W
    env = environment(cfg)
    d, _ = sample_admissible(100000, env, int(cfg["seed"]) + 80000)
    pool = pd.concat([cheap_features(d), reference_labels(d)], axis=1)
    res = {}

    # Identity check: N_A / N_B == 1/R whenever R < 1 and N_A below the cap.
    # Use R itself, not the log_R feature (clipped at ±10 for learning), and a relative deviation.
    R = pool.N_travel / pool.N_torque
    m = (R < 1) & (R > 0) & (pool.N_A < env.N_cap - 1e-9)
    res["identity_max_rel_dev"] = float(np.max(np.abs(pool.N_A[m] / pool.N_B[m] * R[m] - 1.0)))
    res["identity_rows"] = int(m.sum())

    # Binned error ratios vs log R (default operating point)
    bins = np.linspace(-4, 3, 29)
    rows = []
    for name, src in [("default", pool), ("mixed", tr)]:
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = src[(src.log_R >= lo) & (src.log_R < hi) & (src.N_ref > 0.05)]
            if len(g) < 30:
                continue
            for model, col in [("A", "N_A"), ("B", "N_B"), ("B*", "N_Bstar")]:
                ratio = np.log(g[col] / g.N_ref)
                rows.append({"set": name, "logR_mid": 0.5 * (lo + hi), "model": model, "n": len(g),
                             "median_log_ratio": ratio.median(), "q25": ratio.quantile(0.25), "q75": ratio.quantile(0.75),
                             "p_overestimate_50pct": float((g[col] > 1.5 * g.N_ref).mean())})
    pd.DataFrame(rows).to_csv(out / "diagnostic_R_bins.csv", index=False)

    # Collapse across stiffness and torque (mixed dataset): A's log error vs log R by k / tau tercile
    tr = tr[tr.N_ref > 0.05].copy()
    tr["k_tercile"] = pd.qcut(tr.k, 3, labels=["soft", "medium", "stiff"])
    tr["tau_tercile"] = pd.qcut(tr.torque_Nm, 3, labels=["weak", "medium", "strong"])
    tr["logR_bin"] = pd.cut(tr.log_R, bins)
    coll = (tr.assign(err=np.log(tr.N_A / tr.N_ref))
            .groupby(["k_tercile", "logR_bin"], observed=True)["err"].median().reset_index())
    coll["logR_mid"] = coll.logR_bin.apply(lambda iv: iv.mid).astype(float)
    coll.drop(columns="logR_bin").to_csv(out / "diagnostic_R_collapse.csv", index=False)

    # How much of each model's log error do cheap dimensionless indicators explain?
    t = tr
    yA = np.log(t.N_A / t.N_ref).to_numpy()
    yB = np.log(t.N_B / t.N_ref).to_numpy()
    yS = np.log(np.maximum(t.N_Bstar, 1e-6) / t.N_ref).to_numpy()
    logR = np.minimum(t.log_R.to_numpy(), 0.0)  # only R < 1 is informative for A
    gamma = np.log(t.absJ_c / t.Bstar_absJ_end).to_numpy()  # mechanical-advantage gain over the stroke
    lever = (1.0 / t.Bstar_absJ_end).to_numpy()  # proximity to toggle at the stop
    tanphi = np.abs(np.tan(t.phi_end)).to_numpy()
    res["r2"] = {
        "A_error ~ min(log R, 0)": ols_r2(logR[:, None], yA),
        "A_error ~ min(log R,0) + log Gamma + 1/|J_end|": ols_r2(np.column_stack([logR, gamma, lever]), yA),
        "B_error ~ min(log R, 0)": ols_r2(logR[:, None], yB),
        "B_error ~ log Gamma": ols_r2(gamma[:, None], yB),
        "B_error ~ min(log R,0) + log Gamma + 1/|J_end| + |tan phi|": ols_r2(np.column_stack([logR, gamma, lever, tanphi]), yB),
        "B*_error ~ 1/|J_end| + |tan phi|": ols_r2(np.column_stack([lever, tanphi]), yS),
    }
    res["share_A_overestimates_by_50pct"] = float((pool.N_A > 1.5 * pool.N_ref).mean())
    res["share_B_overestimates_by_50pct"] = float((pool.N_B > 1.5 * pool.N_ref).mean())
    res["status_shares_default_pool"] = {STATUS_NAMES[int(k)]: float(v) for k, v in
                                         pool.ref_status.value_counts(normalize=True).items()}
    res["torque_nonmonotone_share"] = float(pool.ref_nonmonotone.mean())
    res["Bstar_minus_C_median_N"] = float((pool.N_Bstar - pool.N_ref).median())
    return res


def b_pick_errors(cfg) -> pd.DataFrame:
    """Mean error of B on its own picks (N), split into lever (B - B*) and friction (B* - C) parts.

    B uses the lever |J| at contact.  Where |J| grows during compression, B exceeds even the frictionless B*.
    """
    env = environment(cfg)
    rec = pd.read_parquet(artifact_dir(cfg, "metrics") / "optimization_records.parquet")
    q = rec[rec.method == "B (corrected)"].reset_index(drop=True)
    designs = q.rename(columns={f"sel_{c}": c for c in "rLhb"}).assign(W=env.W, torque_Nm=env.torque_Nm, k=env.k)
    d = arrays_from_frame(designs, np.deg2rad(env.theta0_deg), np.deg2rad(env.theta_max_deg), env.N_cap)
    f, ref = cheap_features(d), reference_labels(d)["N_ref"]
    return pd.DataFrame({
        "budget": q.budget, "lever_error_N": f.N_B - f.N_Bstar, "friction_error_N": f.N_Bstar - ref,
        "total_error_N": f.N_B - ref, "pct_lever_grows": 100.0 * (f.N_B > f.N_Bstar + 1e-6),
    }).groupby("budget", as_index=False).mean()


def cap_ties(cfg, n_pools: int = 20) -> pd.DataFrame:
    """Reference payload of the designs that A and B* rate at the force cap.

    Predictions are clipped at N_cap, so at large budgets these models choose among tied designs and the
    first in pool order wins.  The best tied design is what a perfect tie-break would have picked.
    """
    env, oc = environment(cfg), cfg["optimization"]
    to_kg = lambda N: payload_from_force(N, env.mu, env.accel)  # noqa: E731
    models = {m: c for m, c in ANALYTIC.items() if c != "N_B"}  # B never reaches the cap at the default stiffness
    rows = []
    for p in range(min(n_pools, oc["n_pools"])):
        d, _ = sample_admissible(oc["pool_size"], env, int(cfg["seed"]) + 50000 + p)  # = test pool p
        feats, ref = cheap_features(d), to_kg(reference_labels(d)["N_ref"].to_numpy())
        for m, col in models.items():
            tied = pd.Series(ref[feats[col].to_numpy() >= env.N_cap - 1e-9])
            rows.append({"method": m, "tied_per_pool": len(tied), "tied_mean_kg": tied.mean(), "tied_best_kg": tied.max()})
    out = pd.DataFrame(rows).groupby("method", sort=False).mean()
    rec = pd.read_parquet(artifact_dir(cfg, "metrics") / "optimization_records.parquet")
    at_cap = rec.assign(at=rec.pred_sel >= to_kg(env.N_cap) - 1e-9).groupby(["method", "budget"])["at"].mean()
    for b in sorted(rec.budget.unique())[-3:]:
        out[f"pct_picks_at_cap_{b}"] = [100 * at_cap[m, b] for m in out.index]
    return out.reset_index()


def unit_costs(cfg) -> pd.DataFrame:
    """Microseconds per design on one CPU thread, each step timed alone (median of 3 runs on one pool).

    Timings recorded inside the parallel experiments depend on machine load, so they cannot be compared.
    Each model is charged only for the features it uses, and only sees those columns.  "As used" means the
    seed ensemble for learned models and a single evaluation for everything else.
    """
    oc, sizes = cfg["optimization"], cfg["optimization"]["surrogate_train_sizes"]
    size, seeds = (10000 if 10000 in sizes else sizes[-1]), cfg["learning"]["seeds"]
    models = load_models({**cfg, "optimization": {**oc, "surrogate_train_sizes": [size]},
                          "learning": {**cfg["learning"], "seeds": seeds[:1]}})
    d, _ = sample_admissible(oc["pool_size"], environment(cfg), int(cfg["seed"]) + 82000)
    closed_form = cheap_features(d, include_bstar=False)
    columns = {"raw": closed_form[RAW], "phys": closed_form, "full": cheap_features(d)}

    def us(f, *args) -> float:
        t = []
        for _ in range(3):
            t0 = time.perf_counter()
            f(*args)
            t.append(time.perf_counter() - t0)
        return 1e6 * float(np.median(t)) / oc["pool_size"]

    torch.set_num_threads(1)
    with threadpool_limits(1):
        ref = us(reference_labels, d)
        feat = {"raw": 0.0, "phys": us(cheap_features, d, False), "full": us(cheap_features, d)}
        rows = [{"method": "C (reference)", "features_us": 0.0, "one_model_us": ref, "as_used_us": ref}]
        for m, col in ANALYTIC.items():
            t = feat["full" if col == "N_Bstar" else "phys"]
            rows.append({"method": m, "features_us": t, "one_model_us": t, "as_used_us": t})
        for (name, _, _), model in models.items():
            t, p = feat[model.spec.features], us(model.predict, columns[model.spec.features])
            rows.append({"method": name, "features_us": t, "one_model_us": t + p, "as_used_us": t + len(seeds) * p})
    out = pd.DataFrame(rows)
    out["relative_to_reference"] = out.as_used_us / ref
    return out


def curated(cfg) -> dict:
    """Presets and failure gallery from actual optimization records (test pool 0)."""
    out = artifact_dir(cfg, "metrics")
    rec = pd.read_parquet(out / "optimization_records.parquet")
    summ = pd.read_csv(out / "optimization_summary.csv")
    top = summ.budget.max()
    cand = summ[(summ.budget == top) & (summ.variant.isin(["-", "ensemble"]))]
    best_method = cand.sort_values("ref_sel", ascending=False).iloc[0]
    env = environment(cfg)

    def pick(method, size, variant, budget, pool=0):
        g = rec[(rec.method == method) & (rec["size"] == size) & (rec.variant == variant) & (rec.budget == budget)
                & (rec.pool == pool)].iloc[0]
        return {k: float(g[f"sel_{k}"]) for k in ("r", "L", "h", "b")} | {
            "pred_kg": float(g.pred_sel), "ref_kg": float(g.ref_sel), "best_kg": float(g.best_ref),
            "status": STATUS_NAMES[int(g.sel_status)], "delta_avail": float(g.sel_delta_avail), "budget": int(budget),
            "method": method}

    # an ordinary, well-performing design: the reference-median pick of random search at budget 100
    d, _ = sample_admissible(2000, env, int(cfg["seed"]) + 81000)
    lab = reference_labels(d)
    q = np.argsort(lab.N_ref.to_numpy())[int(0.8 * len(d))]
    ordinary = {"r": float(d.r[q]), "L": float(d.L[q]), "h": float(d.h[q]), "b": float(d.b[q])}

    presets = {
        "Ordinary design (80th percentile of random designs)": ordinary,
        f"Model A's pick from {top:,} candidates (pool 0)": pick("A (ideal)", 0, "-", top),
        f"Best validated strategy's pick: {best_method.method} (pool 0)":
            pick(best_method.method, int(best_method["size"]), best_method.variant, top),
        f"B* (frictionless) pick from {top:,} candidates (pool 0)": pick("B* (quasi-static, frictionless)", 0, "-", top),
    }
    save_json(presets, out / "app_presets.json")

    gallery = []
    for method, size, variant, why in [
        ("A (ideal)", 0, "-", "contact occurs at the very end of travel: huge mechanical advantage, no compression left"),
        ("B (corrected)", 0, "-",
         "B uses the lever |dG/dθ| at contact; where it grows while closing, B over-predicts, and friction adds to it"),
        ("B* (quasi-static, frictionless)", 0, "-", "near-toggle pick where pin and guide friction cost most"),
        ("NN (raw)", 1000, "ensemble",
         "with 1,000 examples it has not learned the travel limit: it promises force with no compression left"),
    ]:
        rr = rec[(rec.method == method) & (rec["size"] == size) & (rec.variant == variant) & (rec.budget == top)]
        if rr.empty:
            continue
        worst = rr.assign(over=rr.pred_sel - rr.ref_sel).sort_values("over", ascending=False).iloc[0]
        gallery.append({"method": method, "size": int(size), "pool": int(worst.pool), "budget": int(top),
                        "r": worst.sel_r, "L": worst.sel_L, "h": worst.sel_h, "b": worst.sel_b,
                        "pred_kg": worst.pred_sel, "ref_kg": worst.ref_sel, "best_kg": worst.best_ref,
                        "status": STATUS_NAMES[int(worst.sel_status)], "delta_avail": worst.sel_delta_avail,
                        "absJ_c": worst.sel_absJ_c, "mechanism": why,
                        "share_of_pools_overestimate_gt_50pct": float((rr.pred_sel > 1.5 * rr.ref_sel).mean())})
    save_json(gallery, out / "failure_gallery.json")

    # robust presets: nominal optimum vs Monte Carlo optimum at the largest budget, taken from the *typical*
    # pool (q05 difference closest to the median over pools), not an arbitrary one: in a few pools the
    # 256-sample MC pick is itself unlucky and the nominal pick happens to be more robust.
    rp = out / "robust_selection_records.parquet"
    if rp.exists():
        rs = pd.read_parquet(rp)
        nb = rs.budget.max()
        top_b = rs[rs.budget == nb]
        mc_name = [m for m in top_b.method.unique() if m.startswith("Monte Carlo")][0]
        piv = top_b.pivot(index="pool", columns="method", values="q05_sel")
        diff = piv[mc_name] - piv["nominal payload (exact reference)"]
        pool = int((diff - diff.median()).abs().idxmin())
        g = top_b[top_b.pool == pool].set_index("method")
        save_json({
            "Nominal optimum (exact model, no uncertainty)":
                g.loc["nominal payload (exact reference)", ["r", "L", "h", "b"]].to_dict(),
            "Robust optimum (Monte Carlo 5th percentile)": g.loc[mc_name, ["r", "L", "h", "b"]].to_dict(),
        }, out / "robust_presets.json")
    return {"best_method_at_top_budget": best_method.method, "best_method_size": int(best_method["size"])}


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    out = artifact_dir(cfg, "metrics")
    res = r_analysis(cfg)
    unit_costs(cfg).to_csv(out / "unit_costs.csv", index=False)
    try:
        b_pick_errors(cfg).to_csv(out / "b_pick_errors.csv", index=False)
        cap_ties(cfg).to_csv(out / "cap_ties.csv", index=False)
        res.update(curated(cfg))
    except FileNotFoundError as e:
        print("optimization records missing; skipped presets:", e)
    save_json(res, out / "diagnostics.json")
    print({k: v for k, v in res.items() if k != "status_shares_default_pool"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    main(ap.parse_args().config)

