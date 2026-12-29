"""Geometric admissibility and quasi-static force transmission.

Status codes classify every evaluated mechanism.  Codes < ADMISSIBLE_MAX are
*geometric* outcomes decided before any force calculation; the remaining codes
are the limiting condition found by the quasi-static closing simulation.
"""

from __future__ import annotations

import numpy as np

from .config import DesignArrays, Losses
from .kinematics import (
    angle_for_gap,
    dead_centre_angles,
    jaw_gap,
    jaw_gap_rate,
    rod_angle,
    rod_angle_rate,
)

# --- status codes ---------------------------------------------------------
INVALID_GEOMETRY = 0  # rod cannot span crank-to-guide offset somewhere in travel
DIRECTION_REVERSAL = 1  # a toggle (J = 0) lies inside the motor travel
INSUFFICIENT_OPENING = 2  # object cannot enter: G(theta0) < W + clearance
UNREACHABLE = 3  # jaws never touch the object: G(theta_max) >= W
TORQUE_LIMITED = 4  # motor stalls before travel ends / force cap
FORCE_CAP = 5  # controller stops at the permitted force
TRAVEL_LIMITED = 6  # motor reaches theta_max first
SELF_LOCKING = 7  # guide friction exceeds the driving component of rod force
NUMERICAL_FAILURE = 8  # solver did not converge (should never be observed)

STATUS_NAMES = {
    INVALID_GEOMETRY: "invalid geometry",
    DIRECTION_REVERSAL: "direction reversal",
    INSUFFICIENT_OPENING: "insufficient opening",
    UNREACHABLE: "unreachable object",
    TORQUE_LIMITED: "torque-limited",
    FORCE_CAP: "force-cap-limited",
    TRAVEL_LIMITED: "travel-limited",
    SELF_LOCKING: "self-locking",
    NUMERICAL_FAILURE: "numerical failure",
}
GEOMETRIC_FAILURES = (INVALID_GEOMETRY, DIRECTION_REVERSAL, INSUFFICIENT_OPENING, UNREACHABLE)


def _in_window(angle: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """True where angle (mod 2 pi) lies inside [lo, hi]."""
    a = lo + np.mod(angle - lo, 2.0 * np.pi)
    with np.errstate(invalid="ignore"):
        return (a >= lo) & (a <= hi)


def geometric_status(d: DesignArrays) -> tuple[np.ndarray, np.ndarray]:
    """Classify geometry and return (status, contact_angle).

    status is -1 for admissible designs (contact is established inside the
    travel), otherwise one of the geometric failure codes.  Checks are made in
    a fixed priority order so each design gets exactly one label.
    """
    n = len(d)
    status = np.full(n, -1, dtype=np.int8)
    lo, hi = d.theta0, d.theta_max

    # 1. Rod must span |h - r sin(theta)| over the whole travel.  The extreme of
    #    r sin(theta) on [lo, hi] is attained at an endpoint or at +-pi/2.
    cands = [lo, hi]
    for special in (0.5 * np.pi, 1.5 * np.pi, -0.5 * np.pi):
        cands.append(np.where(_in_window(np.full(n, special), lo, hi), special, lo))
    max_off = np.max(np.abs(np.stack([d.h - d.r * np.sin(c) for c in cands])), axis=0)
    invalid = max_off >= d.L
    status[invalid] = INVALID_GEOMETRY

    # 2. Monotone closing requires no toggle inside the travel.
    th_e, th_f = dead_centre_angles(d.r, d.L, d.h)
    rev = _in_window(th_e, lo, hi) | (np.isfinite(th_f) & _in_window(np.nan_to_num(th_f), lo, hi))
    status[(status < 0) & rev] = DIRECTION_REVERSAL

    # 3. Opening and 4. reach.
    G0 = jaw_gap(lo, d.r, d.L, d.h, d.b)
    G1 = jaw_gap(hi, d.r, d.L, d.h, d.b)
    status[(status < 0) & (G0 < d.W + d.entry_clearance)] = INSUFFICIENT_OPENING
    status[(status < 0) & (G1 >= d.W)] = UNREACHABLE

    theta_c = np.full(n, np.nan)
    ok = status < 0
    theta_c[ok] = angle_for_gap(d.W[ok], d.r[ok], d.L[ok], d.h[ok], d.b[ok], lo[ok], hi[ok])
    # The closed form must succeed for every admissible, monotone design.
    bad = ok & ~np.isfinite(theta_c)
    status[bad] = NUMERICAL_FAILURE
    return status, theta_c


def torque_required(
    theta: np.ndarray,
    N: np.ndarray,
    r: np.ndarray,
    L: np.ndarray,
    h: np.ndarray,
    losses: Losses,
) -> np.ndarray:
    """Motor torque (N*mm) needed to keep closing quasi-statically at grip force N.

    Ideal case (all loss coefficients zero) is virtual work:  tau = N |J|.

    With losses (Model C):
      * Carriage x-balance with rod compression Cr, guide normal reactions and
        Coulomb friction.  Two guide bearing points a distance l apart react
        the transverse rod component Cr|sin phi| and the jaw moment N e; the sum
        of the two reaction magnitudes is max(Cr|sin phi|, 2 N e / l).  Hence
            Cr cos(phi) = N + mu_g max(Cr |sin phi|, 2 N e / l)
            Cr = max(N / (cos phi - mu_g |sin phi|), N (1 + 2 mu_g e / l) / cos phi)
      * Power balance at unit crank speed (dissipation is non-negative):
            tau = Cr cos(phi) |J| + mu_p rho Cr (|1 - dphi/dtheta| + |dphi/dtheta|)
        The pin-friction term uses the rod force from the carriage balance,
        which is first-order accurate in mu_p rho / L (about 0.004 here).
    Returns +inf where the carriage self-locks (cos phi <= mu_g |sin phi|).
    """
    J = np.abs(jaw_gap_rate(theta, r, L, h))
    if losses.mu_guide == 0.0 and losses.mu_pin == 0.0:
        return N * J
    phi = rod_angle(theta, r, L, h)
    c, s = np.cos(phi), np.abs(np.sin(phi))
    denom = c - losses.mu_guide * s
    with np.errstate(divide="ignore", invalid="ignore"):
        Cr_a = np.where(denom > 0, N / np.where(denom > 0, denom, 1.0), np.inf)
    Cr_b = N * (1.0 + 2.0 * losses.mu_guide * losses.jaw_height / losses.carriage_length) / c
    Cr = np.maximum(Cr_a, Cr_b)
    dphi = rod_angle_rate(theta, r, L, h)
    pin = losses.mu_pin * losses.pin_radius * (np.abs(1.0 - dphi) + np.abs(dphi))
    with np.errstate(invalid="ignore"):
        tau = Cr * (c * J + pin)
    return np.where(np.isfinite(Cr), tau, np.inf)


def self_locks(theta: np.ndarray, r: np.ndarray, L: np.ndarray, h: np.ndarray, losses: Losses) -> np.ndarray:
    phi = rod_angle(theta, r, L, h)
    return np.cos(phi) - losses.mu_guide * np.abs(np.sin(phi)) <= 0


def cap_angle(d: DesignArrays, theta_c: np.ndarray) -> np.ndarray:
    """Angle where linear pad force k*delta reaches N_cap (closed form); NaN if never."""
    return angle_for_gap(d.W - d.N_cap / d.k, d.r, d.L, d.h, d.b, theta_c, d.theta_max)
