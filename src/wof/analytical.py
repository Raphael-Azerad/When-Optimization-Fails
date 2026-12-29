"""Inexpensive analytical models of achievable grip force.

Model A  (ideal):      N_A = min(tau / |J(theta_c)|, N_cap)
Model B  (corrected):  N_B = min(tau / |J(theta_c)|, k * delta_avail, N_cap)

Both evaluate the transmission only at the contact angle theta_c.  Model A
ignores that force can only be developed by compressing the pads, so it can
recommend mechanisms that touch the object at the very end of their travel.
Model B bounds force by the available compression delta_avail = W - G(theta_max).

The stronger cheap baseline Model B* (exact frictionless quasi-static closing)
is `reference.simulate(..., losses=Losses.ideal())`.
"""

from __future__ import annotations

import numpy as np

from .config import DesignArrays
from .kinematics import jaw_gap, jaw_gap_rate
from .mechanics import geometric_status


def contact_quantities(d: DesignArrays) -> dict[str, np.ndarray]:
    """Cheap contact-point quantities shared by Models A and B (and ML features)."""
    status, theta_c = geometric_status(d)
    ok = status < 0
    Jc = np.where(ok, jaw_gap_rate(np.where(ok, theta_c, d.theta0), d.r, d.L, d.h), np.nan)
    G_end = jaw_gap(d.theta_max, d.r, d.L, d.h, d.b)
    G_open = jaw_gap(d.theta0, d.r, d.L, d.h, d.b)
    delta_avail = np.maximum(0.0, d.W - G_end)
    with np.errstate(divide="ignore", invalid="ignore"):
        N_torque = d.tau / np.abs(Jc)
    N_travel = d.k * delta_avail
    return dict(
        geo_status=status,
        admissible=ok,
        theta_c=theta_c,
        J_c=Jc,
        G_open=G_open,
        G_end=G_end,
        delta_avail=delta_avail,
        travel_after_contact=np.where(ok, d.theta_max - theta_c, np.nan),
        N_torque=N_torque,
        N_travel=N_travel,
    )


def model_A(d: DesignArrays, q: dict | None = None) -> np.ndarray:
    """Ideal virtual-work force at the contact angle, capped.  0 if inadmissible."""
    q = q or contact_quantities(d)
    N = np.minimum(q["N_torque"], d.N_cap)
    return np.where(q["admissible"], N, 0.0)


def model_B(d: DesignArrays, q: dict | None = None) -> np.ndarray:
    """Model A additionally bounded by the compression-limited force."""
    q = q or contact_quantities(d)
    N = np.minimum(np.minimum(q["N_torque"], q["N_travel"]), d.N_cap)
    return np.where(q["admissible"], N, 0.0)
