"""Parameter containers and unit conventions.

Internal units (used everywhere unless a name says otherwise):

* length        millimetres (mm)
* force         newtons (N)
* torque        newton-millimetres (N*mm)   -- user-facing values are N*m
* angle         radians                      -- user-facing values are degrees
* mass          kilograms (kg)
* acceleration  metres per second squared (m/s^2)

All numerical values below are *hypothetical computational assumptions*,
not measurements of a manufactured mechanism.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

G_ACCEL = 9.80665  # standard gravity, m/s^2
NM_TO_NMM = 1000.0  # 1 N*m = 1000 N*mm

# Search box for the four geometric design variables (mm).
DESIGN_BOUNDS: dict[str, tuple[float, float]] = {
    "r": (14.0, 30.0),  # crank length
    "L": (50.0, 85.0),  # connecting-rod length
    "h": (-10.0, 10.0),  # slider-axis offset from motor axis
    "b": (85.0, 155.0),  # motor x-position (fixed jaw face at x = 0)
}
DESIGN_VARS = tuple(DESIGN_BOUNDS)


@dataclass(frozen=True)
class Environment:
    """Operating conditions and task requirements (all hypothetical)."""

    W: float = 40.0  # object width, mm
    torque_Nm: float = 0.20  # available (stall) motor torque, N*m
    mu: float = 0.35  # object/pad static friction coefficient
    k: float = 12.0  # effective gripping stiffness, N/mm
    N_cap: float = 30.0  # maximum permitted gripping force, N
    accel: float = 3.0  # required upward acceleration, m/s^2
    theta0_deg: float = 40.0  # starting (fully open) motor angle
    theta_max_deg: float = 155.0  # end of motor travel
    entry_clearance: float = 2.0  # opening must exceed W by this much, mm

    @property
    def tau(self) -> float:
        """Motor torque in N*mm (internal unit)."""
        return self.torque_Nm * NM_TO_NMM

    @property
    def theta0(self) -> float:
        return float(np.deg2rad(self.theta0_deg))

    @property
    def theta_max(self) -> float:
        return float(np.deg2rad(self.theta_max_deg))

    def with_(self, **kw: float) -> Environment:
        return replace(self, **kw)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Losses:
    """Non-ideal effects included only in the reference simulator (Model C).

    Defaults are plausible but hypothetical values for a small 3D-printed or
    machined gripper; setting every coefficient to zero makes Model C reduce
    exactly to the frictionless quasi-static analysis (Model B*).
    """

    mu_guide: float = 0.15  # Coulomb friction, carriage on linear guide
    mu_pin: float = 0.15  # Coulomb friction in the two rod pins
    pin_radius: float = 1.5  # pin radius, mm (M3 shoulder pins)
    jaw_height: float = 12.0  # height of pad contact above guide axis, mm
    carriage_length: float = 30.0  # distance between guide bearing points, mm

    @classmethod
    def ideal(cls) -> Losses:
        return cls(mu_guide=0.0, mu_pin=0.0)

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Design:
    """A single mechanism geometry (mm)."""

    r: float
    L: float
    h: float
    b: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class DesignArrays:
    """Vectorised collection of designs plus per-design environment arrays.

    Every field is a 1-D float array of identical length. Environment fields
    are per-design so that datasets can mix operating conditions.
    """

    r: np.ndarray
    L: np.ndarray
    h: np.ndarray
    b: np.ndarray
    W: np.ndarray
    tau: np.ndarray  # N*mm
    k: np.ndarray
    N_cap: np.ndarray
    theta0: np.ndarray  # rad
    theta_max: np.ndarray  # rad
    entry_clearance: np.ndarray
    extras: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.r.shape[0])

    @classmethod
    def from_geometry(
        cls,
        r: np.ndarray,
        L: np.ndarray,
        h: np.ndarray,
        b: np.ndarray,
        env: Environment,
        **overrides: np.ndarray,
    ) -> DesignArrays:
        r = np.atleast_1d(np.asarray(r, dtype=float))
        n = r.shape[0]

        def full(v: float) -> np.ndarray:
            return np.full(n, float(v))

        fields = dict(
            r=r,
            L=np.broadcast_to(np.asarray(L, float), (n,)).copy(),
            h=np.broadcast_to(np.asarray(h, float), (n,)).copy(),
            b=np.broadcast_to(np.asarray(b, float), (n,)).copy(),
            W=full(env.W),
            tau=full(env.tau),
            k=full(env.k),
            N_cap=full(env.N_cap),
            theta0=full(env.theta0),
            theta_max=full(env.theta_max),
            entry_clearance=full(env.entry_clearance),
        )
        for key, val in overrides.items():
            fields[key] = np.broadcast_to(np.asarray(val, float), (n,)).copy()
        return cls(**fields)

    @classmethod
    def single(cls, d: Design, env: Environment) -> DesignArrays:
        return cls.from_geometry(d.r, d.L, d.h, d.b, env)

    def subset(self, idx: np.ndarray) -> DesignArrays:
        kw = {k: getattr(self, k)[idx] for k in self.array_fields()}
        return DesignArrays(**kw)

    @staticmethod
    def array_fields() -> tuple[str, ...]:
        return (
            "r", "L", "h", "b", "W", "tau", "k", "N_cap",
            "theta0", "theta_max", "entry_clearance",
        )


def payload_from_force(N: np.ndarray | float, mu: np.ndarray | float, accel: float) -> np.ndarray:
    """Maximum liftable mass for a symmetric two-face friction grasp.

    Two contact faces, each with normal force N and static friction mu, must
    supply m (g + a): m_max = 2 mu N / (g + a).  Units: N -> kg.
    """
    return 2.0 * np.asarray(mu) * np.asarray(N) / (G_ACCEL + accel)
