"""Selection, regret and the experiment protocol."""

import numpy as np
import pandas as pd
import pytest

from wof.config import Environment
from wof.optimization import bootstrap_ci, paired_difference, regret, select_prefix_argmax, summarize
from wof.sampling import sample_admissible


def test_prefix_argmax_matches_brute_force():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=5000)
    budgets = [1, 10, 100, 1000, 5000]
    sel = select_prefix_argmax(pred, budgets)
    for n in budgets:
        assert sel[n] == int(np.argmax(pred[:n]))


def test_ties_broken_by_pool_order():
    pred = np.array([1.0, 3.0, 3.0, 2.0, 3.0])
    assert select_prefix_argmax(pred, [5])[5] == 1


def test_regret_hand_example():
    assert regret(np.array([1.2]), np.array([0.7]))[0] == pytest.approx(0.5)
    assert regret(np.array([1.0]), np.array([1.0]))[0] == 0.0


def test_candidate_pools_identical_for_every_method():
    a, _ = sample_admissible(2000, Environment(), 12345)
    b, _ = sample_admissible(2000, Environment(), 12345)
    for f in ("r", "L", "h", "b"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_summarize_and_paired_difference():
    rows = []
    for p in range(30):
        for m, v in [("good", 1.0 + 0.01 * p), ("bad", 0.5)]:
            rows.append({"pool": p, "budget": 100, "method": m, "ref_sel": v, "pred_sel": v + 0.1, "best_ref": 1.5,
                         "random_ref": 0.4, "sel_travel_limited": m == "bad"})
    df = pd.DataFrame(rows)
    s = summarize(df, ["method", "budget"]).set_index("method")
    assert s.loc["bad", "regret"] == pytest.approx(1.0)
    assert s.loc["bad", "p_severe"] == pytest.approx(1.0)  # 0.5 < 0.5 * 1.5
    assert s.loc["good", "p_travel_limited"] == 0.0
    pdiff = paired_difference(df, "good", "bad", 100)
    assert pdiff["mean_diff"] == pytest.approx(0.645)
    assert pdiff["ci_lo"] < 0.645 < pdiff["ci_hi"]
    lo, hi = bootstrap_ci(np.ones(10))
    assert lo == hi == 1.0
