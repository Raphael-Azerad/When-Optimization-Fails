"""Quasi-static reference simulator against independent scalar oracles."""

import numpy as np
import pytest
from scipy.optimize import brentq

from wof import mechanics as M
from wof.config import Design, DesignArrays, Environment, Losses, payload_from_force
from wof.kinematics import jaw_gap
from wof.reference import simulate
from wof.sampling import sample_admissible

ENV = Environment()


def scalar_oracle(d: Design, env: Environment, losses: Losses, n=20001):
    """Independent first-event search: very fine scan + brentq, one design at a time."""
    r, L, h, b = d.r, d.L, d.h, d.b
    g = lambda t: jaw_gap(t, r, L, h, b) - env.W  # noqa: E731
    thc = brentq(g, env.theta0, env.theta_max, xtol=1e-14)
    N_of = lambda t: env.k * max(0.0, env.W - jaw_gap(t, r, L, h, b))  # noqa: E731
    f = lambda t: float(M.torque_required(np.array(t), np.array(N_of(t)), r, L, h, losses)) - env.tau  # noqa: E731
    grid = np.linspace(thc, env.theta_max, n)
    for a, c in zip(grid[:-1], grid[1:]):
        if N_of(c) >= env.N_cap:  # cap event first?
            tcap = brentq(lambda t: N_of(t) - env.N_cap, a, c, xtol=1e-14)
            if f(tcap) < 0:
                return env.N_cap, M.FORCE_CAP
        if f(c) >= 0:
            return N_of(brentq(f, a, c, xtol=1e-14)), M.TORQUE_LIMITED
    return N_of(env.theta_max), M.TRAVEL_LIMITED


@pytest.mark.parametrize("losses", [Losses.ideal(), Losses()], ids=["ideal", "friction"])
def test_simulator_matches_scalar_oracle(losses):
    d, _ = sample_admissible(40, ENV, seed=11)
    sim = simulate(d, losses)
    for i in range(len(d)):
        N, st = scalar_oracle(Design(d.r[i], d.L[i], d.h[i], d.b[i]), ENV, losses)
        assert sim["N"][i] == pytest.approx(N, abs=1e-6)
        assert sim["status"][i] == st


def test_example_designs_reproduce():
    """Two-design example from the project brief, computed from first principles."""
    m = lambda N: payload_from_force(N, ENV.mu, ENV.accel)  # noqa: E731
    dA = DesignArrays.single(Design(20, 60, 0, 117.3), ENV)
    dB = DesignArrays.single(Design(20, 60, 0, 115.0), ENV)
    sA, sB = simulate(dA, Losses.ideal()), simulate(dB, Losses.ideal())
    assert m(sA["N"][0]) == pytest.approx(0.149, abs=2e-3)
    assert sA["status"][0] == M.TRAVEL_LIMITED
    assert m(sB["N"][0]) == pytest.approx(0.823, abs=2e-3)
    assert sB["status"][0] == M.TORQUE_LIMITED


def test_stall_point_satisfies_torque_balance():
    d, _ = sample_admissible(2000, ENV, seed=3)
    sim = simulate(d)
    t = sim["status"] == M.TORQUE_LIMITED
    tau = M.torque_required(sim["theta_end"][t], sim["N"][t], d.r[t], d.L[t], d.h[t], Losses())
    np.testing.assert_allclose(tau, d.tau[t], rtol=1e-8)


def test_zero_friction_reference_equals_frictionless_model():
    d, _ = sample_admissible(3000, ENV, seed=4)
    a = simulate(d, Losses(mu_guide=0.0, mu_pin=0.0, pin_radius=3.0, jaw_height=50.0))
    b = simulate(d, Losses.ideal())
    np.testing.assert_allclose(a["N"], b["N"], atol=1e-12)


def test_friction_never_increases_force():
    d, _ = sample_admissible(3000, ENV, seed=5)
    assert np.all(simulate(d)["N"] <= simulate(d, Losses.ideal())["N"] + 1e-9)


def test_force_cap_and_travel_limits():
    # Very stiff pads with a strong motor hit the cap; weak pads run out of travel.
    strong = ENV.with_(torque_Nm=2.0, k=200.0)
    s = simulate(DesignArrays.single(Design(20, 60, 0, 115.0), strong))
    assert s["status"][0] == M.FORCE_CAP and s["N"][0] == pytest.approx(30.0)
    soft = ENV.with_(k=1.0)
    s = simulate(DesignArrays.single(Design(20, 60, 0, 115.0), soft))
    assert s["status"][0] == M.TRAVEL_LIMITED
    assert s["N"][0] == pytest.approx(1.0 * (40.0 - jaw_gap(ENV.theta_max, 20, 60, 0, 115.0)))


def test_geometric_failures_produce_zero_force_not_errors():
    d = DesignArrays.from_geometry([20, 20], [60, 60], [0, 0], [80.0, 150.0], ENV)
    s = simulate(d)
    assert list(s["status"]) == [M.INSUFFICIENT_OPENING, M.UNREACHABLE]
    assert np.all(s["N"] == 0.0)


def test_grid_convergence_and_no_numerical_failures():
    d, _ = sample_admissible(5000, ENV, seed=6)
    a = simulate(d, n_grid=257)
    b = simulate(d, n_grid=4097)
    assert not np.any(a["status"] == M.NUMERICAL_FAILURE)
    np.testing.assert_allclose(a["N"], b["N"], atol=1e-6)


def test_chunking_is_invisible():
    d, _ = sample_admissible(3000, ENV, seed=8)
    np.testing.assert_array_equal(simulate(d, chunk=700)["N"], simulate(d, chunk=10**6)["N"])


def test_sampling_is_reproducible_and_admissible():
    a, sa = sample_admissible(1000, ENV, seed=42)
    b, _ = sample_admissible(1000, ENV, seed=42)
    np.testing.assert_array_equal(a.b, b.b)
    assert np.all(M.geometric_status(a)[0] == -1)
    assert 0.3 < sa["accepted_fraction_of_box"] < 0.7
