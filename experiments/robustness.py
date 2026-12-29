"""Robust design under manufacturing and operating uncertainty.

1. Monte Carlo convergence of the payload mean and 5th percentile.
2. Robustness dataset: q05 payload from n_real realizations per nominal design
   (training labels) and from n_real_test realizations (test labels).
3. Cheap robustness estimates: nominal payload, first-order delta method
   (15 reference evaluations), small-sample Monte Carlo (16 evaluations).
4. Learned robustness surrogates (direct, and residual on the delta method).
5. Robust selection: every method picks the design with the best predicted
   q05 within nested budgets of independent pools; picks are re-evaluated with
   a large independent Monte Carlo sample.

Usage:  python experiments/robustness.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from wof.config import G_ACCEL, payload_from_force
from wof.features import cheap_features, reference_labels
from wof.io import artifact_dir, data_dir, load_config, load_json, save_json
from wof.optimization import bootstrap_ci, select_prefix_argmax
from wof.sampling import sample_admissible
from wof.setup import environment
from wof.surrogates import Surrogate, SurrogateSpec
from wof.uncertainty import Tolerances, delta_method_q05, monte_carlo, q05_standard_error, robust_stats

Q_CAP = 2.0 * 0.45 * 30.0 / (G_ACCEL + 3.0)  # largest payload any realization can reach, kg


def robust_table(d, env, tol, n_real, seed, m_req, small_mc) -> pd.DataFrame:
    f = cheap_features(d)
    nom = reference_labels(d)["N_ref"].to_numpy()
    f["m_nominal"] = payload_from_force(nom, env.mu, env.accel)
    dm = delta_method_q05(d, env, tol)
    f["q05_delta"] = dm["q05"]
    f["sigma_delta"] = dm["sigma"]
    f["q05_smallmc"] = robust_stats(monte_carlo(d, small_mc, seed + 1, tol, env), m_req)["q05"]
    st = robust_stats(monte_carlo(d, n_real, seed, tol, env), m_req)
    for k, v in st.items():
        f[f"mc_{k}"] = v
    return f


def specs(chosen: dict) -> dict[str, SurrogateSpec]:
    kw = dict(hidden=tuple(chosen["hidden"]), activation=chosen["activation"], lr=chosen["lr"], label="mc_q05")
    return {
        "GBDT robust (physics)": SurrogateSpec("GBDT robust (physics)", "gbdt", "full", label="mc_q05",
                                               extra=("m_nominal",)),
        "NN robust (direct)": SurrogateSpec("NN robust (direct)", "mlp", "full", extra=("m_nominal",), **kw),
        "NN robust residual on delta method": SurrogateSpec(
            "NN robust residual on delta method", "mlp", "full", "residual", "q05_delta",
            extra=("m_nominal", "q05_delta", "sigma_delta"), **kw),
    }


def main(cfg_path: str) -> None:
    torch.set_num_threads(4)
    cfg = load_config(cfg_path)
    env = environment(cfg)
    rc, S = cfg["robustness"], int(cfg["seed"])
    tol = Tolerances()
    out = artifact_dir(cfg, "metrics")
    t_all = time.perf_counter()
    meta: dict = {"tolerances": tol.as_dict(), "m_req": rc["m_req"], "q_cap": Q_CAP}

    # ---- 1. Monte Carlo convergence on designs spanning the nominal range -----------------
    d, _ = sample_admissible(4000, env, S + 300)
    nom = payload_from_force(reference_labels(d)["N_ref"].to_numpy(), env.mu, env.accel)
    order = np.argsort(nom)
    picks = order[np.unique(np.linspace(0.5, 1.0, rc["convergence_designs"]) * (len(order) - 1)).astype(int)]
    nmax = rc["convergence_max_real"]
    mc = monte_carlo(d.subset(picks), nmax, S + 301, tol, env)
    conv = []
    ns = [2**i for i in range(4, int(np.log2(nmax)) + 1)]
    for j in range(len(picks)):
        row = mc["payload"][j]
        for n in ns:
            conv.append({"design": j, "nominal": nom[picks[j]], "n": n, "mean": row[:n].mean(),
                         "q05": np.quantile(row[:n], 0.05), "q05_se": q05_standard_error(row[:n], 300, j)})
    pd.DataFrame(conv).to_csv(out / "mc_convergence.csv", index=False)
    print(f"convergence done {time.perf_counter() - t_all:.0f}s", flush=True)

    # ---- 2-3. Robustness datasets ------------------------------------------------------------
    t0 = time.perf_counter()
    dtr, _ = sample_admissible(rc["n_nominal_train"], env, S + 310)
    train = robust_table(dtr, env, tol, rc["n_real"], S + 311, rc["m_req"], rc["small_mc"])
    t_train_data = time.perf_counter() - t0
    dte, _ = sample_admissible(rc["n_nominal_test"], env, S + 320)
    test = robust_table(dte, env, tol, rc["n_real_test"], S + 321, rc["m_req"], rc["small_mc"])
    # Label noise of the training labels: re-estimate test designs with n_real realizations.
    test["mc_q05_lowfi"] = robust_stats(monte_carlo(dte, rc["n_real"], S + 322, tol, env), rc["m_req"])["q05"]
    print(f"robust datasets done {time.perf_counter() - t_all:.0f}s", flush=True)
    train.to_parquet(data_dir(cfg) / "robust_train.parquet", index=False)
    test.to_parquet(data_dir(cfg) / "robust_test.parquet", index=False)

    # ---- 4. Surrogates ------------------------------------------------------------------------
    chosen = load_json(out / "chosen_hparams.json")
    y = test["mc_q05"].to_numpy()
    rows, models = [], {}
    for name, col in [("nominal payload (ignores uncertainty)", "m_nominal"),
                      ("delta method (15 evals)", "q05_delta"),
                      (f"small Monte Carlo ({rc['small_mc']} evals)", "q05_smallmc"),
                      (f"Monte Carlo ({rc['n_real']} evals)", "mc_q05_lowfi")]:
        rows.append({"method": name, "seed": 0, **_m(y, test[col].to_numpy())})
    for name, spec in specs(chosen).items():
        for seed in cfg["learning"]["seeds"]:
            s = Surrogate(spec, N_cap=Q_CAP).fit(train, seed=seed)
            rows.append({"method": name, "seed": seed, "fit_seconds": s.fit_seconds, **_m(y, s.predict(test))})
            models[(name, seed)] = s
    acc = pd.DataFrame(rows)
    acc.to_csv(out / "robust_prediction_metrics.csv", index=False)
    print(acc.groupby("method")[["MAE", "RMSE", "spearman"]].mean().round(4), flush=True)

    # ---- 5. Robust selection ------------------------------------------------------------------
    budgets = rc["budgets"]
    recs = []
    for p in range(rc["n_pools"]):
        dp, _ = sample_admissible(rc["pool_size"], env, S + 400 + p)
        tp = robust_table(dp, env, tol, rc["n_real"], S + 500 + p, rc["m_req"], rc["small_mc"])
        preds = {
            "nominal payload (exact reference)": tp["m_nominal"].to_numpy(),
            "nominal B* (frictionless)": payload_from_force(tp["N_Bstar"].to_numpy(), env.mu, env.accel),
            "delta method (15 evals)": tp["q05_delta"].to_numpy(),
            f"small Monte Carlo ({rc['small_mc']} evals)": tp["q05_smallmc"].to_numpy(),
            f"Monte Carlo ({rc['n_real']} evals)": tp["mc_q05"].to_numpy(),
        }
        for name in specs(chosen):
            V = np.stack([models[(name, s)].predict(tp) for s in cfg["learning"]["seeds"]])
            preds[f"{name} (ensemble)"] = V.mean(0)
        sel = {m: select_prefix_argmax(v, budgets) for m, v in preds.items()}
        # Candidates to re-evaluate: every selection plus the top 20 of the 256-sample MC ranking.
        top = np.argsort(-tp["mc_q05"].to_numpy())[:20]
        cand = sorted(set(top.tolist()) | {i for s in sel.values() for i in s.values()})
        fin = robust_stats(monte_carlo(dp.subset(np.array(cand)), rc["n_real_final"], S + 600 + p, tol, env),
                           rc["m_req"])
        fq = dict(zip(cand, fin["q05"]))
        fs = dict(zip(cand, fin["p_success"]))
        for n in budgets:
            in_prefix = [c for c in cand if c < n]
            best_obs = max(fq[c] for c in in_prefix)
            for m, s in sel.items():
                i = s[n]
                recs.append({"pool": p, "budget": n, "method": m, "pred_sel": preds[m][i], "q05_sel": fq[i],
                             "p_success_sel": fs[i], "best_observed_q05": best_obs,
                             "nominal_sel": tp["m_nominal"].iloc[i], "delta_avail_sel": tp["delta_avail"].iloc[i],
                             "index": i, "r": dp.r[i], "L": dp.L[i], "h": dp.h[i], "b": dp.b[i]})
        print(f"  robust pool {p + 1}/{rc['n_pools']}  {time.perf_counter() - t_all:.0f}s", flush=True)
    rec = pd.DataFrame(recs)
    rec.to_parquet(out / "robust_selection_records.parquet", index=False)
    summ = []
    for (m, n), g in rec.groupby(["method", "budget"], sort=False):
        lo, hi = bootstrap_ci(g["q05_sel"].to_numpy())
        summ.append({"method": m, "budget": n, "pools": len(g), "pred_q05": g.pred_sel.mean(),
                     "q05_sel": g.q05_sel.mean(), "q05_lo": lo, "q05_hi": hi,
                     "p_success": g.p_success_sel.mean(), "nominal_sel": g.nominal_sel.mean(),
                     "best_observed_q05": g.best_observed_q05.mean(),
                     "regret_vs_best_observed": (g.best_observed_q05 - g.q05_sel).mean(),
                     "delta_avail_sel": g.delta_avail_sel.mean()})
    pd.DataFrame(summ).to_csv(out / "robust_selection_summary.csv", index=False)

    # ---- cost accounting ---------------------------------------------------------------------
    n_tr = rc["n_nominal_train"]
    meta.update({
        "train_label_seconds": t_train_data,
        "reference_evals_for_training_labels": n_tr * rc["n_real"],
        "reference_evals_per_design": {"monte_carlo": rc["n_real"], "delta": 15, "small_mc": rc["small_mc"],
                                       "nn_direct": 1, "nn_residual": 15},
        "break_even_designs_direct_vs_mc": n_tr * rc["n_real"] / (rc["n_real"] - 1),
        "break_even_designs_residual_vs_mc": n_tr * (rc["n_real"] + 15) / (rc["n_real"] - 15),
        "wall_seconds": time.perf_counter() - t_all,
    })
    save_json(meta, out / "robust_meta.json")
    print(f"done in {time.perf_counter() - t_all:.0f}s")


def _m(y, p):
    from wof.evaluation import metrics

    return metrics(y, p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    main(ap.parse_args().config)
