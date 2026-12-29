"""The Streamlit app starts through its entry point and every page renders without exceptions."""

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from wof.config import payload_from_force  # noqa: E402
from wof.features import LABEL, reference_labels  # noqa: E402
from wof.io import ROOT, load_config  # noqa: E402
from wof.sampling import sample_admissible  # noqa: E402
from wof.setup import environment  # noqa: E402

PAGES = ["pages/mechanism_explorer.py", "pages/optimization_experiment.py", "pages/robustness_explorer.py",
         "pages/research_results.py"]


def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)


def test_app_starts_on_overview():
    at = app().run()
    assert not at.exception, at.exception
    assert any("When Optimization Fails" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = app().run()
    at.switch_page(page).run()
    assert not at.exception, at.exception


def test_mechanism_explorer_reports_inadmissible_geometry():
    at = app().run()
    at.switch_page("pages/mechanism_explorer.py").run()
    at.slider(key="b").set_value(150.0).run()
    assert not at.exception
    assert any("unreachable" in m.value for m in at.markdown)


def test_live_pool_is_the_experiments_pool():
    """At the default budget, pool 0 shows the first 10,000 designs of the experiment's 100,000-design test pool 0."""
    cfg = load_config("configs/full.yaml")
    env = environment(cfg)
    d, _ = sample_admissible(cfg["optimization"]["pool_size"], env, cfg["seed"] + 50000)
    ref = payload_from_force(reference_labels(d.subset(np.arange(10_000)))[LABEL].to_numpy(), env.mu, env.accel)
    at = app().run()
    at.switch_page("pages/optimization_experiment.py").run()
    assert any(f"<b>{ref.max():.3f} kg</b> (candidate {ref.argmax()})" in m.value for m in at.markdown)
