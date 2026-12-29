"""Central experiment: decision quality versus optimization search budget.

For each independent candidate pool (never used for training or tuning):
  every method predicts the grip force of every candidate, picks its best
  candidate within nested budgets, and the pick is scored by the reference
  simulator.  The best reference candidate in the same prefix gives regret.

Methods: analytical A, B, B*; every surrogate of the zoo at several training
sizes and seeds; 3-seed ensembles; ensemble lower-confidence-bound selection
(mean - lambda * spread) with lambda tuned on separate validation pools.

A second, analytical-only sweep repeats the study across pad stiffness k.

Usage:  python experiments/optimization_budget.py --config configs/full.yaml
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from wof.config import payload_from_force
from wof.features import LABEL, cheap_features, reference_labels
from wof.io import artifact_dir, data_dir, load_config, load_json, save_json
from wof.mechanics import TRAVEL_LIMITED
from wof.optimization import paired_difference, select_prefix_argmax, summarize
from wof.sampling import sample_admissible
from wof.setup import environment
from wof.surrogates import ABLATIONS, ZOO, Surrogate

LAMBDAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
ANALYTIC = {"A (ideal)": "N_A", "B (corrected)": "N_B", "B* (quasi-static, frictionless)": "N_Bstar"}
_MODELS: dict = {}


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("*", "star")


def _init(models):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    threadpool_limits(1)  # one OpenMP/BLAS thread per worker process: avoids oversubscription
    _MODELS.update(models)


def pool_job(args) -> dict:
    p, seed, kind, cfg = args
    env = environment(cfg)
    oc = cfg["optimization"]
    budgets = [b for b in oc["budgets"] if b <= oc["pool_size"]]
    d, _ = sample_admissible(oc["pool_size"], env, seed)
    t0 = time.perf_counter()
    feats = cheap_features(d)
    t_feat = time.perf_counter() - t0
    t0 = time.perf_counter()
    lab = reference_labels(d)
    t_ref = time.perf_counter() - t0
    to_kg = lambda N: payload_from_force(N, env.mu, env.accel)  # noqa: E731
    ref = to_kg(lab[LABEL].to_numpy())
    status = lab["ref_status"].to_numpy()
    best = np.maximum.accumulate(ref)
    rand = np.cumsum(ref) / np.arange(1, ref.size + 1)

    preds: dict[tuple, np.ndarray] = {}
    timing = {"features_s": t_feat, "reference_s": t_ref}
    for name, col in ANALYTIC.items():
        preds[(name, 0, "-")] = feats[col].to_numpy()
    for (name, size, seed_m), model in _MODELS.items():
        t0 = time.perf_counter()
        preds[(name, size, f"seed{seed_m}")] = model.predict(feats)
        timing[f"{name}|{size}|{seed_m}"] = time.perf_counter() - t0
    # ensembles and lower-confidence-bound variants
    groups: dict[tuple, list] = {}
    for (name, size, var), v in list(preds.items()):
        if var.startswith("seed"):
            groups.setdefault((name, size), []).append(v)
    for (name, size), vs in groups.items():
        V = np.stack(vs)
        mu, sd = V.mean(0), V.std(0, ddof=1)
        preds[(name, size, "ensemble")] = mu
        for lam in LAMBDAS[1:]:
            preds[(name, size, f"lcb{lam:g}")] = mu - lam * sd

    rows = []
    for (name, size, var), pred in preds.items():
        sel = select_prefix_argmax(pred, budgets)
        for n, i in sel.items():
            rows.append({
                "pool": p, "pool_kind": kind, "budget": n, "method": name, "size": size, "variant": var,
                "pred_sel": float(to_kg(pred[i])), "ref_sel": float(ref[i]), "best_ref": float(best[n - 1]),
                "random_ref": float(rand[n - 1]), "sel_status": int(status[i]),
                "sel_travel_limited": bool(status[i] == TRAVEL_LIMITED),
                "sel_r": d.r[i], "sel_L": d.L[i], "sel_h": d.h[i], "sel_b": d.b[i],
                "sel_delta_avail": float(feats["delta_avail"].iloc[i]),
                "sel_absJ_c": float(feats["absJ_c"].iloc[i]), "sel_index": i,
            })
    return {"rows": rows, "timing": timing}


def stiffness_job(args) -> list[dict]:
    p, seed, k, cfg = args
    env = environment(cfg).with_(k=float(k))
    oc = cfg["optimization"]
    budgets = [b for b in oc["budgets"] if b <= oc["sweep_pool_size"]]
    d, _ = sample_admissible(oc["sweep_pool_size"], env, seed)
    feats = cheap_features(d)
    lab = reference_labels(d)
    to_kg = lambda N: payload_from_force(N, env.mu, env.accel)  # noqa: E731
    ref = to_kg(lab[LABEL].to_numpy())
    best = np.maximum.accumulate(ref)
    rand = np.cumsum(ref) / np.arange(1, ref.size + 1)
    rows = []
    for name, col in ANALYTIC.items():
        pred = feats[col].to_numpy()
        for n, i in select_prefix_argmax(pred, budgets).items():
            rows.append({"pool": p, "k": k, "budget": n, "method": name, "pred_sel": float(to_kg(pred[i])),
                         "ref_sel": float(ref[i]), "best_ref": float(best[n - 1]), "random_ref": float(rand[n - 1]),
                         "sel_travel_limited": bool(lab["ref_status"].iloc[i] == TRAVEL_LIMITED)})
    return rows


def load_models(cfg) -> dict:
    """MLPs from disk (tensors only); GBDTs refitted deterministically on the same subsets."""
    mdir = artifact_dir(cfg, "models")
    chosen = load_json(artifact_dir(cfg, "metrics") / "chosen_hparams.json")
    train = pd.read_parquet(data_dir(cfg) / "train.parquet")
    models = {}
    for spec in {**ZOO, **ABLATIONS}.values():
        for size in cfg["optimization"]["surrogate_train_sizes"]:
            for seed in cfg["learning"]["seeds"]:
                if spec.family == "mlp":
                    models[(spec.name, size, seed)] = Surrogate.load(mdir / f"{slug(spec.name)}__n{size}__s{seed}")
                else:
                    perm = np.random.default_rng(1000 + seed).permutation(len(train))
                    sub = train.iloc[perm[:size]].reset_index(drop=True)
                    models[(spec.name, size, seed)] = Surrogate(spec).fit(sub, seed=seed)
    assert all(tuple(m.spec.hidden) == tuple(chosen["hidden"]) for m in models.values() if m.spec.family == "mlp")
    return models


def main(cfg_path: str, workers: int) -> None:
    cfg = load_config(cfg_path)
    S, oc = int(cfg["seed"]), cfg["optimization"]
    out = artifact_dir(cfg, "metrics")
    t0 = time.perf_counter()
    models = load_models(cfg)
    print(f"loaded {len(models)} surrogates in {time.perf_counter() - t0:.0f}s", flush=True)
    n_val = max(2, oc["n_pools"] // 5)
    jobs = [(p, S + 70000 + p, "validation", cfg) for p in range(n_val)]
    jobs += [(p, S + 50000 + p, "test", cfg) for p in range(oc["n_pools"])]
    rows, timings = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(models,)) as ex:
        for i, r in enumerate(ex.map(pool_job, jobs)):
            rows += r["rows"]
            timings.append(r["timing"])
            if i % 10 == 0:
                print(f"  pool {i + 1}/{len(jobs)}  {time.perf_counter() - t0:6.0f}s", flush=True)
        sweep_jobs = [(p, S + 90000 + 1000 * j + p, k, cfg) for j, k in enumerate(oc["stiffness_sweep"])
                      for p in range(oc["sweep_pools"])]
        sweep_rows = [x for r in ex.map(stiffness_job, sweep_jobs) for x in r]
    df = pd.DataFrame(rows)

    # Tune lambda for LCB selection on validation pools only (largest budget below the pool size).
    tune_budget = sorted(b for b in oc["budgets"] if b < oc["pool_size"])[-1]
    val = df[(df.pool_kind == "validation") & (df.budget == tune_budget)]
    chosen_lambda = {}
    for (name, size), g in val[val.variant.isin(["ensemble"] + [f"lcb{x:g}" for x in LAMBDAS[1:]])].groupby(
            ["method", "size"]):
        score = g.groupby("variant")["ref_sel"].mean()
        best_var = score.idxmax()
        chosen_lambda[f"{name}|{size}"] = 0.0 if best_var == "ensemble" else float(best_var[3:])
    test = df[df.pool_kind == "test"].copy()
    keep = []
    for (name, size, var), _ in test.groupby(["method", "size", "variant"]).groups.items():
        if var.startswith("lcb"):
            lam = chosen_lambda.get(f"{name}|{size}", 0.0)
            keep.append(lam > 0 and abs(float(var[3:]) - lam) < 1e-9)
        else:
            keep.append(True)
    ok = {k for k, v in zip(test.groupby(["method", "size", "variant"]).groups.keys(), keep) if v}
    test = test[[t in ok for t in zip(test.method, test["size"], test.variant)]]
    test.loc[test.variant.str.startswith("lcb"), "variant"] = "ensemble LCB"

    test.to_parquet(out / "optimization_records.parquet", index=False)
    summ = summarize(test, ["method", "size", "variant", "budget"])
    summ.to_csv(out / "optimization_summary.csv", index=False)
    sweep = pd.DataFrame(sweep_rows)
    summarize(sweep.assign(sel_travel_limited=sweep.sel_travel_limited), ["k", "method", "budget"]).to_csv(
        out / "stiffness_sweep_summary.csv", index=False)

    # Paired comparisons at every budget (same pools), surrogates at 10k, ensemble.
    pairs = []
    lab = test.assign(m=lambda x: x.method + " | n=" + x["size"].astype(str) + " | " + x.variant)
    ref_names = {"B*": "B* (quasi-static, frictionless) | n=0 | -", "B": "B (corrected) | n=0 | -",
                 "A": "A (ideal) | n=0 | -"}
    for b in sorted(test.budget.unique()):
        for nm in ["NN residual on B*", "NN (raw)", "NN (physics features)", "GBDT (physics)"]:
            for size in oc["surrogate_train_sizes"]:
                a = f"{nm} | n={size} | ensemble"
                for short, rn in ref_names.items():
                    if short == "A":
                        continue
                    pairs.append(paired_difference(lab, a, rn, b, method_col="m"))
        pairs.append(paired_difference(lab, ref_names["B*"], ref_names["B"], b, method_col="m"))
        pairs.append(paired_difference(lab, ref_names["B"], ref_names["A"], b, method_col="m"))
    pd.DataFrame(pairs).to_csv(out / "optimization_paired.csv", index=False)
    tm = pd.DataFrame(timings).mean().to_dict()
    save_json({"chosen_lambda": chosen_lambda, "lambda_tuned_at_budget": tune_budget, "n_validation_pools": n_val,
               "n_test_pools": oc["n_pools"], "pool_size": oc["pool_size"], "mean_seconds_per_pool": tm,
               "wall_seconds": time.perf_counter() - t0}, out / "optimization_meta.json")
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    main(a.config, a.workers)
