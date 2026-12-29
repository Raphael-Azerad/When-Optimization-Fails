"""Manufacturing and operating uncertainty (hypothetical, not measured tolerances).

Every perturbed quantity is drawn independently and *uniformly* inside a
symmetric band.  With no process data, the uniform distribution is the
maximum-entropy choice for a quantity known only to lie inside a tolerance
band, and it is more pessimistic about the band edges than a truncated normal.

Each realization is evaluated with the reference simulator.  Realizations
that become geometrically inadmissible or never touch the object are kept as
legitimate physical failures with zero payload; they are never dropped.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import spearmanr

from .config import G_ACCEL, DesignArrays, Environment, Losses, payload_from_force
from .mechanics import GEOMETRIC_FAILURES, INSUFFICIENT_OPENING, UNREACHABLE
from .reference import simulate

UNCERTAIN = ("r", "L", "h", "b", "W", "tau", "k", "mu")


@dataclass(frozen=True)
class Tolerances:
    r: float = 0.15  # +- mm
    L: float = 0.20  # +- mm
    h: float = 0.20  # +- mm
    b: float = 0.25  # +- mm
    W: float = 1.00  # +- mm (object-to-object width variation)
    tau_rel: float = 0.10  # +- fraction of nominal torque
    k_rel: float = 0.20  # +- fraction of nominal stiffness
    mu_lo: float = 0.25
    mu_hi: float = 0.45

    def scaled(self, geometry: float = 1.0, width: float = 1.0, torque: float = 1.0,
               stiffness: float = 1.0, friction: float = 1.0) -> Tolerances:
        mid = 0.5 * (self.mu_lo + self.mu_hi)
        half = 0.5 * (self.mu_hi - self.mu_lo) * friction
        return Tolerances(
            r=self.r * geometry, L=self.L * geometry, h=self.h * geometry, b=self.b * geometry,
            W=self.W * width, tau_rel=self.tau_rel * torque, k_rel=self.k_rel * stiffness,
            mu_lo=mid - half, mu_hi=mid + half,
        )

    def as_dict(self) -> dict:
        return asdict(self)


def perturb(d: DesignArrays, n_real: int, rng: np.random.Generator, tol: Tolerances) -> tuple[DesignArrays, dict]:
    """Return n * n_real realizations (design-major order) and the sampled values."""
    n = len(d)
    rep = lambda a: np.repeat(a, n_real)  # noqa: E731
    u = lambda: rng.uniform(-1.0, 1.0, n * n_real)  # noqa: E731
    s = {
        "r": rep(d.r) + tol.r * u(),
        "L": rep(d.L) + tol.L * u(),
        "h": rep(d.h) + tol.h * u(),
        "b": rep(d.b) + tol.b * u(),
        "W": rep(d.W) + tol.W * u(),
        "tau": rep(d.tau) * (1.0 + tol.tau_rel * u()),
        "k": rep(d.k) * (1.0 + tol.k_rel * u()),
        "mu": rng.uniform(tol.mu_lo, tol.mu_hi, n * n_real),
    }
    out = DesignArrays(
        r=s["r"], L=s["L"], h=s["h"], b=s["b"], W=s["W"], tau=s["tau"], k=s["k"],
        N_cap=rep(d.N_cap), theta0=rep(d.theta0), theta_max=rep(d.theta_max),
        entry_clearance=rep(d.entry_clearance),
    )
    return out, s


def monte_carlo(
    d: DesignArrays,
    n_real: int,
    seed: int,
    tol: Tolerances | None = None,
    env: Environment | None = None,
    losses: Losses | None = None,
) -> dict[str, np.ndarray]:
    """Payload realizations, shape (n_designs, n_real), plus status and samples."""
    tol = tol or Tolerances()
    env = env or Environment()
    rng = np.random.default_rng(seed)
    real, samples = perturb(d, n_real, rng, tol)
    sim = simulate(real, losses)
    payload = payload_from_force(sim["N"], samples["mu"], env.accel)
    shape = (len(d), n_real)
    return {
        "payload": payload.reshape(shape),
        "status": sim["status"].reshape(shape),
        "samples": {k: v.reshape(shape) for k, v in samples.items()},
    }


def robust_stats(mc: dict, m_req: float) -> dict[str, np.ndarray]:
    """Per-design statistics of the payload distribution (failures included)."""
    p, st = mc["payload"], mc["status"]
    return {
        "mean": p.mean(axis=1),
        "median": np.median(p, axis=1),
        "std": p.std(axis=1, ddof=1),
        "q05": np.quantile(p, 0.05, axis=1),
        "p_success": (p >= m_req).mean(axis=1),
        "p_no_contact": (st == UNREACHABLE).mean(axis=1),
        "p_no_entry": (st == INSUFFICIENT_OPENING).mean(axis=1),
        "p_geometric_failure": np.isin(st, GEOMETRIC_FAILURES).mean(axis=1),
    }


def q05_standard_error(payload_row: np.ndarray, n_boot: int = 400, seed: int = 0) -> float:
    """Bootstrap standard error of the 5th-percentile estimate for one design."""
    rng = np.random.default_rng(seed)
    n = payload_row.size
    idx = rng.integers(0, n, (n_boot, n))
    return float(np.quantile(payload_row[idx], 0.05, axis=1).std(ddof=1))


def delta_method_q05(d: DesignArrays, env: Environment, tol: Tolerances | None = None,
                     losses: Losses | None = None) -> dict[str, np.ndarray]:
    """First-order (linearised) 5th percentile: m_nom - 1.645 sigma_lin.

    Sensitivities are secant slopes across each tolerance band (central
    differences with step = half-width), which is more robust to kinks than
    an infinitesimal derivative.  Costs 15 reference evaluations per design.
    A Gaussian quantile is used although the inputs are uniform; with 8
    independent inputs the sum is close to normal *if* the response is smooth,
    which is exactly the assumption that fails near contact loss.
    """
    tol = tol or Tolerances()
    mu0 = 0.5 * (tol.mu_lo + tol.mu_hi)
    N0 = simulate(d, losses)["N"]
    c = 2.0 / (G_ACCEL + env.accel)
    var = np.zeros(len(d))
    steps = {
        "r": np.full(len(d), tol.r), "L": np.full(len(d), tol.L), "h": np.full(len(d), tol.h),
        "b": np.full(len(d), tol.b), "W": np.full(len(d), tol.W),
        "tau": d.tau * tol.tau_rel, "k": d.k * tol.k_rel,
    }
    for name, step in steps.items():
        hi = DesignArrays(**{f: getattr(d, f).copy() for f in DesignArrays.array_fields()})
        lo = DesignArrays(**{f: getattr(d, f).copy() for f in DesignArrays.array_fields()})
        setattr(hi, name, getattr(d, name) + step)
        setattr(lo, name, getattr(d, name) - step)
        if not np.any(step > 0):
            continue  # quantity not uncertain: contributes no variance
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (simulate(hi, losses)["N"] - simulate(lo, losses)["N"]) / (2.0 * step)
        slope = np.where(step > 0, slope, 0.0)
        var += (c * mu0 * slope) ** 2 * step**2 / 3.0  # Var(U(-s, s)) = s^2 / 3
    var += (c * N0) ** 2 * (tol.mu_hi - tol.mu_lo) ** 2 / 12.0
    m_nom = c * mu0 * N0
    sigma = np.sqrt(var)
    return {"m_nominal": m_nom, "sigma": sigma, "q05": np.maximum(0.0, m_nom - 1.645 * sigma)}


def rank_importance(mc: dict, i: int) -> dict[str, float]:
    """Squared Spearman correlation of payload with each uncertain input (normalised).

    A simple, assumption-light screening measure for one design; it is not a
    variance decomposition and ignores interactions.
    """
    p = mc["payload"][i]
    out = {}
    for k in UNCERTAIN:
        x = mc["samples"][k][i]
        rho = spearmanr(x, p).statistic if np.ptp(p) > 0 else 0.0
        out[k] = float(np.nan_to_num(rho) ** 2)
    tot = sum(out.values()) or 1.0
    return {k: v / tot for k, v in out.items()}
