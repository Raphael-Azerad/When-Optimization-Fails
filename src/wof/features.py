"""Model inputs, inexpensive physics features, reference labels, diagnostics.

Column groups are kept strictly separate to prevent target leakage:

* RAW        observable design variables and operating conditions
* PHYS       closed-form contact-point quantities (Model A/B level information)
* BSTAR      outputs of the frictionless quasi-static analysis (Model B*);
             cheap and analytical, *not* the reference simulator
* LABEL      reference simulator (Model C) grip force -- never an input
* DIAG       reference diagnostics (limiting condition etc.) -- never an input

No function in this module accepts a `Losses` object: features cannot depend
on the non-ideal physics that defines the reference labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analytical import contact_quantities, model_A, model_B
from .config import DesignArrays, Losses
from .kinematics import jaw_gap_rate, rod_angle, rod_angle_rate
from .mechanics import FORCE_CAP, TORQUE_LIMITED, TRAVEL_LIMITED
from .reference import simulate

RAW = ["r", "L", "h", "b", "W", "torque_Nm", "k"]
PHYS = [
    "theta_c", "absJ_c", "absJ_end", "delta_avail", "travel_after_contact",
    "N_torque", "N_travel", "log_R", "phi_c", "dphi_c", "phi_end", "dphi_end",
    "N_A", "N_B", "open_margin", "r_over_L", "h_over_L",
]
BSTAR = ["N_Bstar", "Bstar_theta_end", "Bstar_absJ_end", "Bstar_torque", "Bstar_travel", "Bstar_cap"]
LABEL = "N_ref"
DIAG = ["ref_status", "ref_theta_end", "ref_nonmonotone"]

FEATURE_SETS = {
    "raw": RAW,
    "phys": RAW + PHYS,
    "full": RAW + PHYS + BSTAR,
}


def cheap_features(d: DesignArrays, include_bstar: bool = True) -> pd.DataFrame:
    """All inexpensive inputs for admissible designs (no reference simulation)."""
    q = contact_quantities(d)
    if not np.all(q["admissible"]):
        raise ValueError("cheap_features expects geometrically admissible designs")
    thc = q["theta_c"]
    f = pd.DataFrame({
        "r": d.r, "L": d.L, "h": d.h, "b": d.b, "W": d.W,
        "torque_Nm": d.tau / 1000.0, "k": d.k,
    })
    f["theta_c"] = thc
    f["absJ_c"] = np.abs(q["J_c"])
    f["absJ_end"] = np.abs(jaw_gap_rate(d.theta_max, d.r, d.L, d.h))
    f["delta_avail"] = q["delta_avail"]
    f["travel_after_contact"] = q["travel_after_contact"]
    f["N_torque"] = np.minimum(q["N_torque"], 1e3)
    f["N_travel"] = q["N_travel"]
    with np.errstate(divide="ignore"):
        f["log_R"] = np.clip(np.log(q["N_travel"] / q["N_torque"]), -10.0, 10.0)
    f["phi_c"] = rod_angle(thc, d.r, d.L, d.h)
    f["dphi_c"] = rod_angle_rate(thc, d.r, d.L, d.h)
    f["phi_end"] = rod_angle(d.theta_max, d.r, d.L, d.h)
    f["dphi_end"] = rod_angle_rate(d.theta_max, d.r, d.L, d.h)
    f["N_A"] = model_A(d, q)
    f["N_B"] = model_B(d, q)
    f["open_margin"] = q["G_open"] - d.W
    f["r_over_L"] = d.r / d.L
    f["h_over_L"] = d.h / d.L
    if include_bstar:
        s = simulate(d, Losses.ideal())
        f["N_Bstar"] = s["N"]
        f["Bstar_theta_end"] = s["theta_end"]
        f["Bstar_absJ_end"] = np.abs(s["J_end"])
        f["Bstar_torque"] = (s["status"] == TORQUE_LIMITED).astype(float)
        f["Bstar_travel"] = (s["status"] == TRAVEL_LIMITED).astype(float)
        f["Bstar_cap"] = (s["status"] == FORCE_CAP).astype(float)
    return f


def reference_labels(d: DesignArrays, losses: Losses | None = None) -> pd.DataFrame:
    """Reference-simulator outputs (labels and diagnostics), kept separate from features."""
    s = simulate(d, losses)
    return pd.DataFrame({
        LABEL: s["N"],
        "ref_status": s["status"],
        "ref_theta_end": s["theta_end"],
        "ref_nonmonotone": s["torque_nonmonotone"],
    })


def design_frame(d: DesignArrays, losses: Losses | None = None) -> pd.DataFrame:
    """Features + labels + diagnostics in one table (columns grouped as above)."""
    return pd.concat([cheap_features(d), reference_labels(d, losses)], axis=1)


def arrays_from_frame(df: pd.DataFrame, theta0: float, theta_max: float, N_cap: float,
                      entry_clearance: float = 2.0) -> DesignArrays:
    """Rebuild DesignArrays from the RAW columns of a stored table."""
    n = len(df)
    return DesignArrays(
        r=df["r"].to_numpy(float), L=df["L"].to_numpy(float), h=df["h"].to_numpy(float),
        b=df["b"].to_numpy(float), W=df["W"].to_numpy(float), tau=1000.0 * df["torque_Nm"].to_numpy(float),
        k=df["k"].to_numpy(float), N_cap=np.full(n, N_cap), theta0=np.full(n, theta0),
        theta_max=np.full(n, theta_max), entry_clearance=np.full(n, entry_clearance),
    )
