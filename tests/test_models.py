"""Learned surrogates: shapes, determinism, persistence, leakage, preprocessing."""

import numpy as np
import pandas as pd
import pytest

from wof.config import Environment, Losses
from wof.features import BSTAR, DIAG, FEATURE_SETS, LABEL, PHYS, RAW, cheap_features, design_frame
from wof.sampling import EnvRanges, sample_admissible
from wof.surrogates import ZOO, Surrogate, SurrogateSpec

ENV = Environment()


@pytest.fixture(scope="module")
def frames():
    d, _ = sample_admissible(1500, ENV, 99, env_ranges=EnvRanges())
    df = design_frame(d)
    return df.iloc[:1200].reset_index(drop=True), df.iloc[1200:].reset_index(drop=True)


FAST = dict(max_steps=400, eval_every=100, patience=3)


def test_feature_sets_exclude_labels_and_diagnostics():
    for cols in FEATURE_SETS.values():
        assert LABEL not in cols
        assert not set(DIAG) & set(cols)
    assert set(FEATURE_SETS["raw"]) == set(RAW)
    assert set(FEATURE_SETS["full"]) == set(RAW + PHYS + BSTAR)


def test_features_do_not_depend_on_reference_physics():
    d, _ = sample_admissible(500, ENV, 5)
    a = design_frame(d, Losses())
    b = design_frame(d, Losses(mu_guide=0.4, mu_pin=0.4))
    cols = FEATURE_SETS["full"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert not np.allclose(a[LABEL], b[LABEL])  # labels do change


@pytest.mark.parametrize("name", list(ZOO))
def test_output_shape_range_and_determinism(frames, name):
    tr, te = frames
    spec = ZOO[name]
    if spec.family == "mlp":
        from dataclasses import replace

        spec = replace(spec, **FAST)
    p1 = Surrogate(spec).fit(tr, seed=3).predict(te)
    p2 = Surrogate(spec).fit(tr, seed=3).predict(te)
    assert p1.shape == (len(te),)
    assert np.all((p1 >= 0) & (p1 <= 30.0))
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_mlp_save_load_roundtrip(frames, tmp_path):
    from dataclasses import replace

    tr, te = frames
    s = Surrogate(replace(ZOO["NN residual on B*"], **FAST)).fit(tr, seed=0)
    s.save(tmp_path / "m")
    s2 = Surrogate.load(tmp_path / "m")
    np.testing.assert_allclose(s.predict(te), s2.predict(te), rtol=1e-6)
    # loaded with weights_only=True: only tensors in the file
    import torch

    sd = torch.load((tmp_path / "m").with_suffix(".pt"), weights_only=True)
    assert all(isinstance(v, torch.Tensor) for v in sd.values())


def test_constant_training_column_does_not_explode(frames):
    """Regression: a rare indicator absent from a small training set once produced z-scores of 1e8."""
    from dataclasses import replace

    tr, te = frames
    tr = tr.copy()
    tr["Bstar_cap"] = 0.0
    te = te.copy()
    te.loc[:, "Bstar_cap"] = 1.0
    s = Surrogate(replace(ZOO["NN residual on B*"], **FAST)).fit(tr, seed=0)
    assert np.all(s.x_std > 0.5 * 1e-6)
    p = s.predict(te)
    assert np.median(np.abs(p - te[LABEL])) < 3.0


def test_residual_target_is_label_minus_base(frames):
    tr, _ = frames
    s = Surrogate(SurrogateSpec("r", "mlp", "full", "residual", "N_Bstar"))
    np.testing.assert_allclose(s._target(tr), tr[LABEL] - tr["N_Bstar"])


def test_cheap_features_reject_inadmissible_designs():
    from wof.config import DesignArrays

    d = DesignArrays.from_geometry([20], [60], [0], [150.0], ENV)  # never reaches the object
    with pytest.raises(ValueError):
        cheap_features(d)
