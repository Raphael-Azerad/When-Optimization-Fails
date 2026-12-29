"""Budgeted design selection and decision-quality metrics.

A *search budget* n means the optimizer sees the first n candidates of a pool
(nested prefixes, so larger budgets contain smaller ones) and selects the
candidate with the highest *predicted* performance.  The selection is then
scored with the reference simulator.  Ties are broken by pool order, which is
random, so no method benefits from a systematic tie-break.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_prefix_argmax(pred: np.ndarray, budgets: list[int]) -> dict[int, int]:
    """Index of the first maximum of pred[:n] for every budget n (one pass)."""
    out = {}
    run_max = np.maximum.accumulate(pred)
    for n in budgets:
        m = run_max[n - 1]
        out[n] = int(np.argmax(pred[:n] >= m))
    return out


def regret(best: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Regret = best reference performance in the pool - reference of the selection."""
    return np.asarray(best) - np.asarray(selected)


def bootstrap_ci(x: np.ndarray, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean over independent pools."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, (n_boot, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(df: pd.DataFrame, group: list[str], severe_fraction: float = 0.5) -> pd.DataFrame:
    """Aggregate per-pool selection records into decision-quality metrics.

    Expects columns: pool, budget, ref_sel, pred_sel, best_ref, random_ref, sel_travel_limited.
    Each pool is one independent replicate; CIs are bootstrapped over pools.
    """
    rows = []
    for key, g in df.groupby(group, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        reg = regret(g["best_ref"].to_numpy(), g["ref_sel"].to_numpy())
        lo, hi = bootstrap_ci(g["ref_sel"].to_numpy())
        rlo, rhi = bootstrap_ci(reg)
        rows.append({
            **dict(zip(group, key)),
            "pools": int(g["pool"].nunique()),
            "pred_sel": g["pred_sel"].mean(),
            "ref_sel": g["ref_sel"].mean(),
            "ref_sel_lo": lo,
            "ref_sel_hi": hi,
            "overestimate": (g["pred_sel"] - g["ref_sel"]).mean(),
            "best_ref": g["best_ref"].mean(),
            "regret": reg.mean(),
            "regret_lo": rlo,
            "regret_hi": rhi,
            "recovered_pct": 100.0 * (g["ref_sel"] / g["best_ref"]).mean(),
            "gain_over_random": (g["ref_sel"] - g["random_ref"]).mean(),
            "p_severe": float((g["ref_sel"] < severe_fraction * g["best_ref"]).mean()),
            "p_travel_limited": float(g["sel_travel_limited"].mean()),
        })
    return pd.DataFrame(rows)


def paired_difference(df: pd.DataFrame, a: str, b: str, budget: int, col: str = "ref_sel",
                      method_col: str = "method") -> dict:
    """Paired (same pools) difference a - b: mean, bootstrap CI, standardized effect size."""
    x = df[(df[method_col] == a) & (df["budget"] == budget)].set_index("pool")[col]
    y = df[(df[method_col] == b) & (df["budget"] == budget)].set_index("pool")[col]
    d = (x - y).dropna().to_numpy()
    lo, hi = bootstrap_ci(d)
    sd = d.std(ddof=1) if d.size > 1 else float("nan")
    return {"a": a, "b": b, "budget": budget, "n_pools": int(d.size), "mean_diff": float(d.mean()), "ci_lo": lo,
            "ci_hi": hi, "effect_size_dz": float(d.mean() / sd) if sd > 0 else float("nan"),
            "a_better_fraction": float((d > 0).mean())}
