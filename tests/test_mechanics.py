"""Force transmission, admissibility and the analytical models."""

import numpy as np
import pytest

from wof import mechanics as M
from wof.analytical import contact_quantities, model_A, model_B
from wof.config import Design, DesignArrays, Environment, Losses, payload_from_force
from wof.kinematics import jaw_gap_rate, rod_angle

ENV = Environment()


def one(r=20.0, L=60.0, h=0.0, b=115.0, env=ENV):
    return DesignArrays.single(Design(r, L, h, b), env)


def test_unit_conversion():
    assert ENV.tau == pytest.approx(200.0)  # 0.20 N*m -> 200 N*mm
    assert ENV.theta_max == pytest.approx(155 * np.pi / 180)


def test_payload_formula():
    # 2 * 0.35 * 30 N / (9.80665 + 3) = 21 / 12.80665 = 1.63977 kg
    assert payload_from_force(30.0, 0.35, 3.0) == pytest.approx(1.63977, rel=1e-5)
    assert payload_from_force(30.0, 0.0, 3.0) == 0.0  # zero friction holds nothing


def test_ideal_torque_equals_statics():
    """Virtual work N|J| must equal the moment of the rod force about the motor."""
    rng = np.random.default_rng(0)
    th = rng.uniform(0.8, 2.6, 100)
    r, L, h = rng.uniform(14, 30, 100), rng.uniform(50, 85, 100), rng.uniform(-10, 10, 100)
    N = rng.uniform(1, 30, 100)
    phi = rod_angle(th, r, L, h)
    rod_force = N / np.cos(phi)  # carriage x-balance, frictionless
    statics = r * rod_force * np.sin(th - phi)  # |r x F|
    np.testing.assert_allclose(M.torque_required(th, N, r, L, h, Losses.ideal()), statics, rtol=1e-10)


def test_losses_never_reduce_required_torque():
    rng = np.random.default_rng(1)
    th = rng.uniform(0.8, 2.6, 500)
    r, L, h = rng.uniform(14, 30, 500), rng.uniform(50, 85, 500), rng.uniform(-10, 10, 500)
    N = rng.uniform(0, 30, 500)
    ideal = M.torque_required(th, N, r, L, h, Losses.ideal())
    real = M.torque_required(th, N, r, L, h, Losses())
    assert np.all(real >= ideal - 1e-12)


def test_drawer_effect_hand_calculation():
    # With phi = 0 (h = r sin theta), no pin friction: rod force = N (1 + 2 mu e / l).
    th, r, L = 2.0, 20.0, 60.0
    h = r * np.sin(th)
    lo = Losses(mu_guide=0.2, mu_pin=0.0, jaw_height=10.0, carriage_length=40.0)
    J = abs(jaw_gap_rate(th, r, L, h))
    assert M.torque_required(th, 10.0, r, L, h, lo) == pytest.approx(10.0 * 1.1 * J, rel=1e-12)


def test_status_classification():
    st = lambda **kw: M.geometric_status(one(**kw))[0][0]  # noqa: E731
    assert st(b=115.0) == -1  # admissible
    assert st(b=80.0) == M.INSUFFICIENT_OPENING  # G(40 deg) = 36.7 mm < W + 2 mm
    assert st(b=150.0) == M.UNREACHABLE  # never closes onto the object
    assert st(r=30.0, L=35.0, h=-10.0) == M.INVALID_GEOMETRY  # |h - r sin 90deg| = 40 > L
    env = Environment(theta_max_deg=200.0)
    assert M.geometric_status(one(env=env))[0][0] == M.DIRECTION_REVERSAL  # passes toggle at 180 deg


def test_zero_available_compression_gives_zero_force():
    # Choose b so that G(theta_max) is exactly W: contact only at the end of travel.
    from wof.kinematics import jaw_gap

    th = ENV.theta_max
    b = 117.3 - (jaw_gap(th, 20, 60, 0, 117.3) - ENV.W) - 1e-9
    d = one(b=b)
    q = contact_quantities(d)
    assert q["delta_avail"][0] == pytest.approx(0.0, abs=1e-6)
    assert model_B(d, q)[0] == pytest.approx(0.0, abs=1e-4)
    assert model_A(d, q)[0] > 10.0  # the ideal model still predicts a large force


def test_model_B_never_exceeds_model_A_and_cap():
    from wof.sampling import sample_admissible

    d, _ = sample_admissible(5000, ENV, seed=7)
    q = contact_quantities(d)
    A, Bm = model_A(d, q), model_B(d, q)
    assert np.all(Bm <= A + 1e-12)
    assert np.all(A <= ENV.N_cap + 1e-12)
    assert np.all(Bm >= 0)


def test_example_design_A_is_travel_limited():
    q = contact_quantities(one(b=117.3))
    assert q["delta_avail"][0] == pytest.approx(0.228, abs=2e-3)
    assert payload_from_force(model_A(one(b=117.3))[0], ENV.mu, ENV.accel) == pytest.approx(0.952, abs=2e-3)
