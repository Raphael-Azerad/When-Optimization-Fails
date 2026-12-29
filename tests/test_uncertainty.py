"""Monte Carlo uncertainty model."""

import numpy as np
import pytest

from wof.config import Design, DesignArrays, Environment
from wof.mechanics import UNREACHABLE
from wof.uncertainty import Tolerances, delta_method_q05, monte_carlo, perturb, robust_stats

ENV = Environment()


def test_perturbations_stay_inside_bands():
    d = DesignArrays.single(Design(20, 60, 0, 115), ENV)
    real, s = perturb(d, 5000, np.random.default_rng(0), Tolerances())
    assert np.all(np.abs(s["r"] - 20) <= 0.15) and np.all(np.abs(s["W"] - 40) <= 1.0)
    assert np.all(np.abs(s["tau"] / 200 - 1) <= 0.10 + 1e-12)
    assert s["mu"].min() >= 0.25 and s["mu"].max() <= 0.45


def test_zero_tolerance_reproduces_nominal():
    from wof.reference import simulate

    tol = Tolerances(0, 0, 0, 0, 0, 0, 0, 0.35, 0.35)
    d = DesignArrays.single(Design(20, 60, 0, 115), ENV)
    mc = monte_carlo(d, 64, 1, tol, ENV)
    nominal = 2 * 0.35 * simulate(d)["N"][0] / (9.80665 + 3)
    np.testing.assert_allclose(mc["payload"], nominal, rtol=1e-12)


def test_failed_realizations_are_kept_with_zero_payload():
    # Design A has only 0.23 mm of compression: a +-1 mm width variation loses contact often.
    d = DesignArrays.single(Design(20, 60, 0, 117.3), ENV)
    mc = monte_carlo(d, 4000, 2, Tolerances(), ENV)
    st = robust_stats(mc, 0.5)
    lost = mc["status"] == UNREACHABLE
    assert lost.mean() > 0.2
    assert np.all(mc["payload"][lost] == 0.0)
    assert mc["payload"].shape == (1, 4000)  # nothing dropped
    assert st["p_no_contact"][0] == pytest.approx(lost.mean())


def test_reproducible_under_seed():
    d = DesignArrays.single(Design(22, 65, 2, 120), ENV)
    a = monte_carlo(d, 256, 5, Tolerances(), ENV)["payload"]
    b = monte_carlo(d, 256, 5, Tolerances(), ENV)["payload"]
    np.testing.assert_array_equal(a, b)


def test_monte_carlo_mean_converges():
    d = DesignArrays.single(Design(20, 60, 0, 113.0), ENV)
    m1 = monte_carlo(d, 20000, 1, Tolerances(), ENV)["payload"].mean()
    m2 = monte_carlo(d, 20000, 2, Tolerances(), ENV)["payload"].mean()
    assert abs(m1 - m2) < 0.01  # two independent estimates agree to within ~3 standard errors


def test_delta_method_is_exact_for_friction_only_uncertainty():
    # Only mu varies (uniform 0.25-0.45) and payload is linear in mu: sigma_lin is exact.
    tol = Tolerances(0, 0, 0, 0, 0, 0, 0, 0.25, 0.45)
    d = DesignArrays.single(Design(20, 60, 0, 113.0), ENV)
    dm = delta_method_q05(d, ENV, tol)
    pay = monte_carlo(d, 200000, 3, tol, ENV)["payload"][0]
    assert dm["sigma"][0] == pytest.approx(pay.std(), rel=0.01)
