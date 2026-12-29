"""Reproducible sampling of mechanically admissible designs.

Designs are drawn i.i.d. uniformly from the box DESIGN_BOUNDS and rejected if
they are geometrically inadmissible (cannot accept the object, never touch it,
invalid or non-monotone linkage).  I.i.d. sampling is used deliberately:
the optimization experiment studies how the *maximum over n i.i.d. candidates*
behaves as n grows (the optimizer's curse), and low-discrepancy sequences lose
their structure after rejection anyway.  Rejection statistics are returned so
they can be reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DESIGN_BOUNDS, DesignArrays, Environment
from .mechanics import STATUS_NAMES, geometric_status


@dataclass(frozen=True)
class EnvRanges:
    """Ranges of observable operating conditions for mixed-condition datasets."""

    W: tuple[float, float] = (36.0, 44.0)  # mm
    torque_Nm: tuple[float, float] = (0.12, 0.28)  # N*m
    k_log: tuple[float, float] = (6.0, 24.0)  # N/mm, log-uniform


def sample_box(n: int, rng: np.random.Generator, bounds: dict | None = None) -> dict[str, np.ndarray]:
    bounds = bounds or DESIGN_BOUNDS
    return {k: rng.uniform(lo, hi, n) for k, (lo, hi) in bounds.items()}


def sample_env(n: int, rng: np.random.Generator, ranges: EnvRanges) -> dict[str, np.ndarray]:
    lo, hi = np.log(ranges.k_log[0]), np.log(ranges.k_log[1])
    return {
        "W": rng.uniform(*ranges.W, n),
        "tau": 1000.0 * rng.uniform(*ranges.torque_Nm, n),
        "k": np.exp(rng.uniform(lo, hi, n)),
    }


def sample_admissible(
    n: int,
    env: Environment,
    seed: int,
    env_ranges: EnvRanges | None = None,
    bounds: dict | None = None,
    accept: callable | None = None,
) -> tuple[DesignArrays, dict]:
    """Draw exactly n admissible designs.

    If env_ranges is given, W, tau and k vary per design (observable inputs);
    otherwise every design uses `env`.  `accept` optionally imposes an extra
    region filter on the geometry dict (used for hold-out experiments).
    The batch size depends on n, so a smaller n does not return a prefix of a
    larger sample: for nested budgets, draw the full pool once and slice it.
    Returns the designs and rejection statistics.
    """
    rng = np.random.default_rng(seed)
    got: list[DesignArrays] = []
    n_drawn = 0
    rejected: dict[str, int] = {}
    have = 0
    while have < n:
        m = max(1024, int(1.6 * (n - have)) + 64)
        g = sample_box(m, rng, bounds)
        over = sample_env(m, rng, env_ranges) if env_ranges else {}
        d = DesignArrays.from_geometry(g["r"], g["L"], g["h"], g["b"], env, **over)
        n_drawn += m
        status, _ = geometric_status(d)
        keep = status < 0
        for code in np.unique(status[~keep]):
            rejected[STATUS_NAMES[int(code)]] = rejected.get(STATUS_NAMES[int(code)], 0) + int((status == code).sum())
        if accept is not None:
            region = accept(g)
            rejected["outside region"] = rejected.get("outside region", 0) + int((keep & ~region).sum())
            keep &= region
        idx = np.where(keep)[0][: n - have]
        got.append(d.subset(idx))
        have += idx.size
    out = DesignArrays(**{k: np.concatenate([getattr(p, k) for p in got]) for k in DesignArrays.array_fields()})
    stats = {
        "drawn": n_drawn,
        "accepted_fraction_of_box": float(1.0 - sum(v for k, v in rejected.items() if k != "outside region") / n_drawn),
        "rejected_by_reason": rejected,
    }
    return out, stats
