"""Train and evaluate the surrogate zoo (Experiments A-F).

Stages
  1. Architecture/learning-rate sweep on *validation* data only (n = 10k).
  2. Experiment F (data efficiency) on nested subsets, several seeds; the same
     fits give Experiments A (i.i.d.), D (sensitive strata) and E (changed
     operating conditions).  Selected MLPs are saved for the optimization study.
  3. Experiments B (geometric extrapolation) and C (unfamiliar combinations):
     retrain on training data with a region removed.

Usage:  python experiments/train_models.py --config configs/full.yaml [--workers 7]
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from wof.evaluation import ANALYTICAL, evaluate_rows
from wof.features import LABEL
from wof.io import artifact_dir, data_dir, load_config, load_json, save_json
from wof.surrogates import ABLATIONS, ZOO, Surrogate, SurrogateSpec

_DATA: dict[str, pd.DataFrame] = {}
TESTS_F = ["test_iid", "test_env_k", "test_env_tau", "test_hidden_friction"]


def _init(ddir: str) -> None:
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    threadpool_limits(1)  # one OpenMP/BLAS thread per worker process: avoids oversubscription
    for f in os.listdir(ddir):
        if f.endswith(".parquet"):
            _DATA[f[:-8]] = pd.read_parquet(os.path.join(ddir, f))


def _subset(train: pd.DataFrame, size: int, seed: int, region: str | None, cfg: dict) -> pd.DataFrame:
    ds = cfg["datasets"]
    if region == "no_large_r":
        train = train[train["r"] <= ds["holdout_r_min"]]
    elif region == "no_corner":
        train = train[~((train["r"] > ds["combo_r_min"]) & (train["L"] < ds["combo_L_max"]))]
    perm = np.random.default_rng(1000 + seed).permutation(len(train))  # nested subsets per seed
    return train.iloc[perm[:size]].reset_index(drop=True)


def job(args: tuple) -> dict:
    spec, size, seed, region, tests, cfg, save_path = args
    df = _subset(_DATA["train"], size, seed, region, cfg)
    s = Surrogate(spec).fit(df, seed=seed)
    rows = []
    for t in tests:
        te = _DATA[t]
        t0 = time.perf_counter()
        p = s.predict(te)
        dt = time.perf_counter() - t0
        base = dict(model=spec.name, size=size, seed=seed, train_region=region or "full", test=t,
                    fit_seconds=s.fit_seconds, predict_us_per_design=1e6 * dt / len(te))
        rows += evaluate_rows(te[LABEL].to_numpy(), p, te, base, use_strata=(t == "test_iid"))
    if save_path and spec.family == "mlp":
        s.save(save_path)
    hist = s.history if (seed == 0 and spec.family == "mlp") else None
    return {"rows": rows, "history": hist, "key": (spec.name, size, seed, region)}


def analytical_rows(tests: list[str], region_tag: str = "full") -> list[dict]:
    rows = []
    for t in tests:
        te = _DATA[t]
        for name, col in ANALYTICAL.items():
            base = dict(model=name, size=0, seed=0, train_region=region_tag, test=t, fit_seconds=0.0,
                        predict_us_per_design=float("nan"))
            rows += evaluate_rows(te[LABEL].to_numpy(), te[col].to_numpy(), te, base, use_strata=(t == "test_iid"))
    return rows


def sweep(cfg, ex, workers) -> dict:
    grid = []
    for hidden in [(64, 64, 32), (128, 128, 64, 32), (256, 256, 128)]:
        for act in ["silu", "relu"]:
            for lr in [1e-3, 3e-3]:
                grid.append((hidden, act, lr))
    jobs = []
    for name in ["NN (raw)", "NN (physics features)"]:
        for hidden, act, lr in grid:
            spec = replace(ZOO[name], hidden=hidden, activation=act, lr=lr)
            jobs.append((spec, 10000 if cfg["_name"] == "full" else 2000, 0, None, [], cfg, None))
    res = list(ex.map(_sweep_job, jobs))
    df = pd.DataFrame(res)
    df["rank"] = df.groupby("model")["best_val_mse"].rank()
    best = df.groupby(["hidden", "activation", "lr"])["rank"].mean().idxmin()
    df.to_csv(artifact_dir(cfg, "metrics") / "hparam_sweep.csv", index=False)
    print(df.sort_values(["model", "best_val_mse"]).to_string(index=False))
    return {"hidden": tuple(int(x) for x in best[0].strip("()").split(",") if x.strip()), "activation": best[1],
            "lr": float(best[2])}


def _sweep_job(args):
    spec, size, seed, region, _, cfg, _ = args
    df = _subset(_DATA["train"], size, seed, region, cfg)
    s = Surrogate(spec).fit(df, seed=seed)
    return {"model": spec.name, "hidden": str(spec.hidden), "activation": spec.activation, "lr": spec.lr,
            "best_val_mse": s.history["best_val_mse"], "steps": s.history["steps"], "fit_seconds": s.fit_seconds}


def main(cfg_path: str, workers: int, only: list[str] | None = None) -> None:
    cfg = load_config(cfg_path)
    ddir = str(data_dir(cfg))
    _init(ddir)
    mdir, metdir = artifact_dir(cfg, "models"), artifact_dir(cfg, "metrics")
    L = cfg["learning"]
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(ddir,)) as ex:
        if only:  # supplement an existing run with additional (non-MLP) models
            chosen = load_json(metdir / "chosen_hparams.json")
        else:
            chosen = sweep(cfg, ex, workers)
            print("chosen MLP hyper-parameters (validation only):", chosen)
            save_json(chosen, metdir / "chosen_hparams.json")

        def tuned(spec: SurrogateSpec) -> SurrogateSpec:
            return replace(spec, hidden=chosen["hidden"], activation=chosen["activation"], lr=chosen["lr"]) \
                if spec.family == "mlp" else spec

        specs = [tuned(s) for s in {**ZOO, **ABLATIONS}.values() if not only or s.name in only]
        save_sizes = set(cfg["optimization"]["surrogate_train_sizes"])
        jobs = []
        for seed in L["seeds"]:
            for size in L["train_sizes"]:
                for spec in specs:
                    path = None
                    if size in save_sizes:
                        slug = spec.name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("*", "star")
                        path = mdir / f"{slug}__n{size}__s{seed}"
                    jobs.append((spec, size, seed, None, TESTS_F, cfg, path))
        n_gen = L["generalization_train_size"]
        for region, test in [("no_large_r", "test_extrap_r"), ("no_corner", "test_combo")]:
            for seed in L["seeds"]:
                for spec in specs:
                    jobs.append((spec, n_gen, seed, region, [test, "test_iid"], cfg, None))
        # Large fits first for better load balancing.
        jobs.sort(key=lambda j: -j[1])
        rows, hists = [], {}
        for i, out in enumerate(ex.map(job, jobs)):
            rows += out["rows"]
            if out["history"]:
                hists[f"{out['key'][0]}|{out['key'][1]}|{out['key'][3] or 'full'}"] = out["history"]
            if i % 20 == 0:
                print(f"  {i + 1}/{len(jobs)} jobs  {time.perf_counter() - t_start:7.0f}s", flush=True)
    if only:
        old = pd.read_csv(metdir / "prediction_metrics.csv")
        old = old[~old.model.isin(only)]
        pd.concat([old, pd.DataFrame(rows)]).to_csv(metdir / "prediction_metrics.csv", index=False)
    else:
        rows += analytical_rows(TESTS_F + ["test_extrap_r", "test_combo"])
        pd.DataFrame(rows).to_csv(metdir / "prediction_metrics.csv", index=False)
        save_json(hists, metdir / "training_histories.json")
    print(f"done in {time.perf_counter() - t_start:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--only", nargs="*", help="train only these zoo models and merge into existing metrics")
    a = ap.parse_args()
    main(a.config, a.workers, a.only)
