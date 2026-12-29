"""Kinematics checked against independently constructed oracles."""

import numpy as np
import pytest
from scipy.optimize import brentq

from wof.kinematics import (
    angle_for_gap,
    dead_centre_angles,
    jaw_gap,
    jaw_gap_rate,
    joint_positions,
    rod_angle,
    rod_angle_rate,
)

RNG = np.random.default_rng(123)
R = RNG.uniform(14, 30, 200)
L = RNG.uniform(50, 85, 200)
H = RNG.uniform(-10, 10, 200)
B = RNG.uniform(85, 155, 200)
TH = RNG.uniform(np.deg2rad(40), np.deg2rad(155), 200)


def slider_by_circle_intersection(theta, r, L, h, b):
    """Oracle: intersect the circle |X - P| = L with the line y = h via a quadratic."""
    px, py = b + r * np.cos(theta), r * np.sin(theta)
    # (x - px)^2 + (h - py)^2 - L^2 = 0  ->  x^2 - 2 px x + (px^2 + (h-py)^2 - L^2) = 0
    roots = np.roots([1.0, -2.0 * px, px**2 + (h - py) ** 2 - L**2])
    return float(np.min(roots.real))  # carriage on the fixed-jaw side of the pin


def test_gap_matches_circle_line_intersection():
    for i in range(50):
        expected = slider_by_circle_intersection(TH[i], R[i], L[i], H[i], B[i])
        assert jaw_gap(TH[i], R[i], L[i], H[i], B[i]) == pytest.approx(expected, abs=1e-9)


def test_rod_length_is_preserved():
    for i in range(50):
        p = joint_positions(TH[i], R[i], L[i], H[i], B[i])
        assert np.hypot(p["P"][0] - p["S"][0], p["P"][1] - p["S"][1]) == pytest.approx(L[i], abs=1e-9)
        assert p["S"][1] == H[i]


def test_hand_calculated_example():
    # r=20, L=60, h=0, b=117.3 at 155 deg, evaluated by hand with a calculator:
    # r cos = -18.1262, r sin = 8.4524, sqrt(3600 - 71.443) = 59.4017 -> G = 39.772
    th = np.deg2rad(155.0)
    assert jaw_gap(th, 20, 60, 0, 117.3) == pytest.approx(39.772, abs=1e-3)


def test_derivative_matches_central_difference():
    eps = 1e-6
    fd = (jaw_gap(TH + eps, R, L, H, B) - jaw_gap(TH - eps, R, L, H, B)) / (2 * eps)
    np.testing.assert_allclose(jaw_gap_rate(TH, R, L, H), fd, rtol=1e-6, atol=1e-6)


def test_rod_angle_rate_matches_central_difference():
    eps = 1e-6
    fd = (rod_angle(TH + eps, R, L, H) - rod_angle(TH - eps, R, L, H)) / (2 * eps)
    np.testing.assert_allclose(rod_angle_rate(TH, R, L, H), fd, rtol=1e-6, atol=1e-8)


def test_J_equals_projected_crank_velocity():
    # J = -r sin(theta - phi) / cos(phi): the statics/kinematic identity used in the docs.
    phi = rod_angle(TH, R, L, H)
    np.testing.assert_allclose(jaw_gap_rate(TH, R, L, H), -R * np.sin(TH - phi) / np.cos(phi), rtol=1e-10)


def test_gripper_closes_monotonically_inside_default_box():
    th = np.linspace(np.deg2rad(40), np.deg2rad(155), 400)[:, None]
    assert np.all(jaw_gap_rate(th, R, L, H) < 0)


def test_dead_centres_have_zero_rate():
    te, tf = dead_centre_angles(R, L, H)
    np.testing.assert_allclose(jaw_gap_rate(te, R, L, H), 0.0, atol=1e-9)
    ok = np.isfinite(tf)
    np.testing.assert_allclose(jaw_gap_rate(tf[ok], R[ok], L[ok], H[ok]), 0.0, atol=1e-9)


def test_closed_form_contact_angle_matches_brentq():
    lo, hi = np.deg2rad(40), np.deg2rad(155)
    W = 40.0
    for i in range(200):
        g = lambda t, i=i: jaw_gap(t, R[i], L[i], H[i], B[i]) - W  # noqa: E731
        th = angle_for_gap(W, R[i], L[i], H[i], B[i], lo, hi)
        if g(lo) > 0 > g(hi):
            assert th == pytest.approx(brentq(g, lo, hi, xtol=1e-14), abs=1e-9)
        else:
            assert np.isnan(th)
