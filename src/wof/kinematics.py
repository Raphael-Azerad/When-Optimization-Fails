"""Exact planar kinematics of the offset slider-crank gripper.

Coordinate system (all lengths in mm, angles in rad):

* The stationary jaw face lies on the line x = 0.
* The motor (crank) axis is at O = (b, 0).
* The crank pin is at P = (b + r cos(theta), r sin(theta)).
* The carriage (movable jaw) slides along the horizontal line y = h.
* The carriage pin is at S = (x_s, h) with |P - S| = L.

Assembly branch: the carriage lies on the *motor side* of the fixed jaw and
to the *left* of the crank pin (x_s < x_P), i.e. the rod points from the
carriage up/down and to the right, toward the crank pin:

    x_s = G(theta) = b + r cos(theta) - sqrt(L^2 - (h - r sin(theta))^2)

The movable jaw face coincides with x_s, so G is the jaw separation. Rotating
the crank counter-clockwise (theta increasing) moves the pin left and closes
the gripper between the two dead-centre (toggle) positions.

The rod angle phi is measured from +x to the vector S -> P:
    sin(phi) = (r sin(theta) - h) / L,   cos(phi) = sqrt(L^2 - (h - r sin)^2) / L > 0.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray | float


def rod_offset(theta: ArrayLike, r: ArrayLike, h: ArrayLike) -> np.ndarray:
    """s = h - r sin(theta): vertical offset between carriage pin and crank pin."""
    return np.asarray(h) - np.asarray(r) * np.sin(theta)


def sqrt_term(theta: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike) -> np.ndarray:
    """S = sqrt(L^2 - s^2); NaN where the rod cannot span the offset (invalid)."""
    s = rod_offset(theta, r, h)
    arg = np.asarray(L) ** 2 - s**2
    with np.errstate(invalid="ignore"):
        return np.where(arg > 0.0, np.sqrt(np.where(arg > 0.0, arg, 1.0)), np.nan)


def jaw_gap(theta: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike, b: ArrayLike) -> np.ndarray:
    """G(theta): unloaded jaw separation (mm)."""
    return np.asarray(b) + np.asarray(r) * np.cos(theta) - sqrt_term(theta, r, L, h)


def jaw_gap_rate(theta: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike) -> np.ndarray:
    """J(theta) = dG/dtheta (mm/rad).  Negative while the gripper closes.

    J = -r sin(theta) - r cos(theta) (h - r sin(theta)) / sqrt(L^2 - (h - r sin)^2)
      = -r sin(theta - phi) / cos(phi)
    """
    s = rod_offset(theta, r, h)
    S = sqrt_term(theta, r, L, h)
    r = np.asarray(r)
    return -r * np.sin(theta) - r * np.cos(theta) * s / S


def rod_angle(theta: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike) -> np.ndarray:
    """phi (rad): angle of the rod S->P above the +x axis."""
    s = rod_offset(theta, r, h)
    return np.arcsin(np.clip(-s / np.asarray(L), -1.0, 1.0))


def rod_angle_rate(theta: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike) -> np.ndarray:
    """dphi/dtheta = r cos(theta) / (L cos(phi))."""
    return np.asarray(r) * np.cos(theta) / sqrt_term(theta, r, L, h)


def joint_positions(theta: float, r: float, L: float, h: float, b: float) -> dict[str, tuple[float, float]]:
    """Joint coordinates for drawing; uses exactly the same equations."""
    O = (b, 0.0)
    P = (b + r * np.cos(theta), r * np.sin(theta))
    xs = float(jaw_gap(theta, r, L, h, b))
    S = (xs, h)
    return {"O": O, "P": (float(P[0]), float(P[1])), "S": S}


def dead_centre_angles(r: ArrayLike, L: ArrayLike, h: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Toggle angles where J = 0 (crank and rod collinear).

    Extended dead centre (|OS| = L + r, gap minimal):  theta_e = pi - asin(h / (L + r))
    Folded dead centre   (|OS| = L - r, gap maximal):  theta_f = -asin(h / (L - r))
    Returned in (-pi, 2 pi); theta_f is NaN if |h| > L - r (no folded toggle).
    """
    r, L, h = np.asarray(r, float), np.asarray(L, float), np.asarray(h, float)
    theta_e = np.pi - np.arcsin(np.clip(h / (L + r), -1, 1))
    ratio = h / (L - r)
    with np.errstate(invalid="ignore"):
        theta_f = np.where(np.abs(ratio) <= 1.0, -np.arcsin(np.clip(ratio, -1, 1)), np.nan)
    return theta_e, theta_f


def angle_for_gap(
    target: ArrayLike, r: ArrayLike, L: ArrayLike, h: ArrayLike, b: ArrayLike,
    lo: ArrayLike, hi: ArrayLike,
) -> np.ndarray:
    """Closed-form angle in [lo, hi] at which G(theta) = target on this branch.

    Squaring G = target  <=>  (b - target + r cos)^2 + (h - r sin)^2 = L^2 gives
        A cos(theta) + B sin(theta) = C
    with A = 2 r D, B = -2 h r, C = L^2 - D^2 - r^2 - h^2, D = b - target.
    The extraneous root of the squared equation is rejected by requiring
    D + r cos(theta) >= 0 (the square root is non-negative) and theta in [lo, hi].
    Returns NaN where no such root exists.
    """
    r, L, h, b = (np.asarray(x, float) for x in (r, L, h, b))
    D = b - np.asarray(target, float)
    A = 2.0 * r * D
    B = -2.0 * h * r
    C = L**2 - D**2 - r**2 - h**2
    R = np.hypot(A, B)
    alpha = np.arctan2(B, A)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = C / R
    ok = np.abs(c) <= 1.0
    beta = np.arccos(np.clip(c, -1.0, 1.0))
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    out = np.full(np.broadcast(r, lo).shape, np.nan)
    two_pi = 2.0 * np.pi
    for cand in (alpha + beta, alpha - beta):
        # map into the window [lo, lo + 2 pi)
        cand = lo + np.mod(cand - lo, two_pi)
        valid = ok & (cand <= hi + 1e-12) & (D + r * np.cos(cand) >= -1e-9)
        out = np.where(np.isnan(out) & valid, cand, out)
    return out
