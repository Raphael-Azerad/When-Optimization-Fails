"""Prediction-accuracy metrics and evaluation strata."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ANALYTICAL = {"A (ideal)": "N_A", "B (corrected)": "N_B", "B* (quasi-static, frictionless)": "N_Bstar"}


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    e = p - y
    ae = np.abs(e)
    ss = float(((y - y.mean()) ** 2).sum())
    return {
        "n": int(y.size),
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt((e**2).mean())),
        "MedAE": float(np.median(ae)),
        "P95AE": float(np.quantile(ae, 0.95)),
        "bias": float(e.mean()),
        "R2": float(1.0 - (e**2).sum() / ss) if ss > 0 else float("nan"),
        "spearman": float(spearmanr(y, p).statistic) if y.size > 2 else float("nan"),
    }


def strata(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Mechanically sensitive regions, defined only from cheap observable features."""
    return {
        "all": np.ones(len(df), bool),
        "compression nearly binding (R < 2)": df["log_R"].to_numpy() < np.log(2.0),
        "small compression (delta_avail < 1 mm)": df["delta_avail"].to_numpy() < 1.0,
        "high mechanical advantage (|J_c| < 8 mm/rad)": df["absJ_c"].to_numpy() < 8.0,
        "high predicted force (N_B* >= 20 N)": df["N_Bstar"].to_numpy() >= 20.0,
    }


def evaluate_rows(y: np.ndarray, p: np.ndarray, df: pd.DataFrame, base: dict, use_strata: bool) -> list[dict]:
    rows = []
    regions = strata(df) if use_strata else {"all": np.ones(len(df), bool)}
    for name, m in regions.items():
        if m.sum() < 10:
            continue
        rows.append({**base, "stratum": name, **metrics(y[m], p[m])})
    return rows
