"""Quasi-static closing simulator (reference Model C, and frictionless Model B*).

For an admissible mechanism the motor rotates from the contact angle theta_c
toward theta_max.  At each angle the pads are compressed by

    delta(theta) = W - G(theta) >= 0,      N(theta) = k delta(theta)

and the motor must supply tau_req(theta) (see mechanics.torque_required).
Closing stops at the *first* of three events along the continuous motion:

    torque:  tau_req(theta) = tau        (motor stalls)
    cap:     N(theta) = N_cap            (force-limited controller stops)
    travel:  theta = theta_max           (end of motor travel)

Because tau_req need not be monotone in theta, the torque event is located by
scanning a dense grid for the first sign change and refining it by bisection
(not by solving tau_req = tau globally, which could return a later, physically
unreachable root).  The cap event is solved in closed form.

This is a *computational reference*, not physical ground truth.  It excludes:
non-linear or viscoelastic pad behaviour, link and frame elasticity, backlash,
dynamics and impact, motor torque-speed effects, object rotation or slip
during closing, and wear.
"""

from __future__ import annotations

import numpy as np

from .config import DesignArrays, Losses
from .kinematics import jaw_gap, jaw_gap_rate
from .mechanics import (
    FORCE_CAP,
    NUMERICAL_FAILURE,
    SELF_LOCKING,
    TORQUE_LIMITED,
    TRAVEL_LIMITED,
    cap_angle,
    geometric_status,
    self_locks,
    torque_required,
)

DEFAULT_GRID = 257
BISECTION_STEPS = 60


def _tau_excess(theta, d: DesignArrays, idx, losses: Losses):
    delta = np.maximum(0.0, d.W[idx] - jaw_gap(theta, d.r[idx], d.L[idx], d.h[idx], d.b[idx]))
    N = d.k[idx] * delta
    return torque_required(theta, N, d.r[idx], d.L[idx], d.h[idx], losses) - d.tau[idx]


def _simulate_chunk(d: DesignArrays, losses: Losses, n_grid: int) -> dict[str, np.ndarray]:
    n = len(d)
    status, theta_c = geometric_status(d)
    ok = np.where(status < 0)[0]
    theta_end = np.full(n, np.nan)
    nonmono = np.zeros(n, dtype=bool)

    if ok.size:
        th_c = theta_c[ok]
        th_cap = cap_angle(d.subset(ok), th_c)
        hit_cap = np.isfinite(th_cap)
        th_lim = np.where(hit_cap, th_cap, d.theta_max[ok])

        # Dense scan on [theta_c, theta_lim] for the first torque crossing.
        u = np.linspace(0.0, 1.0, n_grid)[None, :]
        grid = th_c[:, None] + (th_lim - th_c)[:, None] * u
        idx = ok[:, None]
        f = _tau_excess(grid, d, idx, losses)
        crossed = f >= 0.0
        any_cross = crossed.any(axis=1)
        first = np.argmax(crossed, axis=1)

        # Diagnostic: torque requirement decreasing somewhere before the stop.
        df = np.diff(f, axis=1)
        mask = np.arange(n_grid - 1)[None, :] < np.where(any_cross, first, n_grid - 1)[:, None]
        nonmono[ok] = ((df < -1e-9) & mask).any(axis=1)

        th_stop = th_lim.copy()
        st = np.where(hit_cap, FORCE_CAP, TRAVEL_LIMITED).astype(np.int8)

        rows = np.where(any_cross)[0]
        if rows.size:
            a = grid[rows, np.maximum(first[rows] - 1, 0)]
            b = grid[rows, first[rows]]
            ridx = ok[rows]
            for _ in range(BISECTION_STEPS):
                m = 0.5 * (a + b)
                fm = _tau_excess(m, d, ridx, losses)
                pos = fm >= 0.0
                b = np.where(pos, m, b)
                a = np.where(pos, a, m)
            th_stop[rows] = b
            st[rows] = TORQUE_LIMITED
            locked = self_locks(b, d.r[ridx], d.L[ridx], d.h[ridx], losses)
            st[rows[locked]] = SELF_LOCKING
            bad = np.abs(b - a) > 1e-9
            st[rows[bad]] = NUMERICAL_FAILURE

        theta_end[ok] = th_stop
        status[ok] = st

    G_stop = np.where(np.isfinite(theta_end), jaw_gap(np.nan_to_num(theta_end), d.r, d.L, d.h, d.b), np.nan)
    delta = np.where(np.isfinite(theta_end), np.maximum(0.0, d.W - G_stop), 0.0)
    N = np.minimum(d.k * delta, d.N_cap)  # cap event is exact; min() only removes round-off
    N = np.where(status == SELF_LOCKING, 0.0, N)
    J_end = np.where(np.isfinite(theta_end), jaw_gap_rate(np.nan_to_num(theta_end), d.r, d.L, d.h), np.nan)
    return dict(
        status=status,
        theta_c=theta_c,
        theta_end=theta_end,
        delta_end=delta,
        N=N,
        J_end=J_end,
        torque_nonmonotone=nonmono,
    )


def simulate(
    d: DesignArrays,
    losses: Losses | None = None,
    n_grid: int = DEFAULT_GRID,
    chunk: int = 20000,
) -> dict[str, np.ndarray]:
    """Run the quasi-static closing simulation for every design in `d`.

    losses=None uses the default non-ideal reference (Model C);
    losses=Losses.ideal() gives the frictionless analysis (Model B*).
    Grip force N is 0 for every geometric failure (a legitimate physical outcome).
    """
    losses = Losses() if losses is None else losses
    n = len(d)
    if n <= chunk:
        return _simulate_chunk(d, losses, n_grid)
    parts = [_simulate_chunk(d.subset(np.arange(i, min(i + chunk, n))), losses, n_grid) for i in range(0, n, chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def closing_curve(d: DesignArrays, i: int, losses: Losses | None = None, n: int = 400) -> dict[str, np.ndarray]:
    """Full-travel curves for one design (used for plots; same equations)."""
    losses = Losses() if losses is None else losses
    th = np.linspace(d.theta0[i], d.theta_max[i], n)
    r, L, h, b = d.r[i], d.L[i], d.h[i], d.b[i]
    G = jaw_gap(th, r, L, h, b)
    J = jaw_gap_rate(th, r, L, h)
    delta = np.maximum(0.0, d.W[i] - G)
    Nk = d.k[i] * delta
    return dict(
        theta=th,
        G=G,
        J=J,
        delta=delta,
        N_pad=Nk,
        tau_req=torque_required(th, Nk, r, L, h, losses),
        tau_req_ideal=torque_required(th, Nk, r, L, h, Losses.ideal()),
        N_ideal_local=np.minimum(d.tau[i] / np.abs(J), d.N_cap[i]),
    )
