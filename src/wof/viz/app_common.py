"""Helpers shared by the Streamlit pages (caching, loading, small UI pieces)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ..config import Design, DesignArrays, Environment, Losses, payload_from_force
from ..io import ROOT, load_config, load_json
from ..mechanics import STATUS_NAMES
from .style import INK_2, spread

ART = ROOT / "artifacts"
METRICS = ART / "metrics"
MODELS = ART / "models"

CSS = """
<style>
  .block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1320px;}
  h1 {font-weight: 650; letter-spacing: -0.015em; font-size: 1.85rem !important;}
  h2 {font-weight: 600; letter-spacing: -0.01em; font-size: 1.3rem !important; margin-top: 0.6rem;}
  h3 {font-weight: 600; font-size: 1.05rem !important; color: #333;}
  .wof-kicker {color:#1b64be; font-size:0.78rem; letter-spacing:0.08em; text-transform:uppercase; font-weight:600;}
  .wof-lede {color:#444; font-size:1.0rem; max-width: 62rem; line-height:1.5;}
  .wof-note {color:#666; font-size:0.86rem; line-height:1.45;}
  .wof-stat {border-left: 2px solid #d9d6cf; padding: 0.1rem 0 0.1rem 0.7rem; margin-bottom: 0.6rem;}
  .wof-stat .lab {color:#666; font-size:0.76rem; text-transform: uppercase; letter-spacing: 0.04em;}
  .wof-stat .val {color:#191919; font-size:1.25rem; font-weight:600; font-variant-numeric: tabular-nums;}
  .wof-stat .sub {color:#777; font-size:0.78rem;}
  .wof-flag {border-left: 3px solid #c93c3d; background:#fbf3f2; padding:0.55rem 0.8rem; color:#3b2222;
             font-size:0.9rem; margin: 0.4rem 0 0.8rem 0;}
  .wof-ok {border-left: 3px solid #1b64be; background:#f1f5fb; padding:0.55rem 0.8rem; color:#1c2a3c;
           font-size:0.9rem; margin: 0.4rem 0 0.8rem 0;}
  .wof-warn {border-left: 3px solid #c98a0b; background:#fbf7ee; padding:0.55rem 0.8rem; color:#3b3020;
             font-size:0.9rem; margin: 0.4rem 0 0.8rem 0;}
  div[data-testid="stMetricValue"] {font-size: 1.25rem;}
  [data-testid="stSidebar"] {border-right: 1px solid #e6e3dc;}
  .stTabs [data-baseweb="tab-list"] {gap: 1.2rem;}
  .stTabs [data-baseweb="tab"] {padding-left: 0; padding-right: 0;}
</style>
"""

LIMIT_EXPLANATION = {
    "torque-limited": "The motor stalls: the torque needed to compress the pads further, N·|dG/dθ| plus friction "
                      "losses, reaches the available motor torque before the end of travel.",
    "travel-limited": "The motor reaches its maximum angle before the pads are compressed enough. Grip force is "
                      "limited to k·δ_available, however favourable the mechanical advantage looks at contact.",
    "force-cap-limited": "The force-limited controller stops at the maximum permitted grip force.",
    "unreachable object": "The jaws never touch the object: even at the maximum motor angle the gap is wider than "
                          "the object.",
    "insufficient opening": "At the starting angle the jaws are not open wide enough (gap < object width + "
                            "entry clearance), so the object cannot be inserted.",
    "invalid geometry": "The rod is too short to span the vertical offset between crank pin and carriage axis at "
                        "some motor angle: the linkage cannot be assembled over the whole travel.",
    "direction reversal": "A toggle (dead-centre) position lies inside the motor travel, so the jaw would stop "
                          "closing and start opening again.",
    "self-locking": "Guide friction exceeds the driving component of the rod force: the carriage jams.",
    "numerical failure": "The solver did not converge. This should never happen; please report the parameters.",
}


def page_setup(title: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(kicker: str, title: str, lede: str | None = None) -> None:
    st.markdown(f'<div class="wof-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f"# {title}")
    if lede:
        st.markdown(f'<div class="wof-lede">{lede}</div>', unsafe_allow_html=True)


def stat(label: str, value: str, sub: str = "") -> str:
    return f'<div class="wof-stat"><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


def box(kind: str, html: str) -> None:
    st.markdown(f'<div class="wof-{kind}">{html}</div>', unsafe_allow_html=True)


def status_name(code: int) -> str:
    return STATUS_NAMES.get(int(code), "admissible")


@st.cache_data(show_spinner=False)
def full_config() -> dict:
    return load_config("configs/full.yaml")


def default_env() -> Environment:
    from ..setup import environment

    return environment(full_config())


def has_results() -> bool:
    return (METRICS / "optimization_summary.csv").exists()


@st.cache_data(show_spinner=False)
def read_csv(name: str) -> pd.DataFrame | None:
    p = METRICS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def read_parquet(name: str) -> pd.DataFrame | None:
    p = METRICS / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def read_json(name: str):
    p = METRICS / name
    return load_json(p) if p.exists() else None


def label_line_ends(fig, x: float, ends: list[tuple[float, str]], gap: float) -> None:
    """Name each line at its right end. ends: [(y, text)]; labels stay at least `gap` (in y units) apart."""
    for y, (_, text) in zip(spread([y for y, _ in ends], gap), ends):
        fig.add_annotation(x=x, y=y, text=text, xanchor="left", xshift=8, showarrow=False, font=dict(size=11, color=INK_2))


def to_kg(N, env: Environment):
    return payload_from_force(N, env.mu, env.accel)


def evaluate_design(d: Design, env: Environment) -> dict:
    """All model outputs for one design (fast; no caching needed)."""
    from ..analytical import contact_quantities, model_A, model_B
    from ..reference import simulate

    a = DesignArrays.single(d, env)
    q = contact_quantities(a)
    sC = simulate(a)
    sB = simulate(a, Losses.ideal())
    out = {k: (float(v[0]) if np.ndim(v) else v) for k, v in q.items()}
    out.update(N_A=float(model_A(a, q)[0]), N_B=float(model_B(a, q)[0]), N_Bstar=float(sB["N"][0]),
               N_C=float(sC["N"][0]), status_C=int(sC["status"][0]), status_Bstar=int(sB["status"][0]),
               theta_end_C=float(sC["theta_end"][0]), theta_end_Bstar=float(sB["theta_end"][0]),
               nonmonotone=bool(sC["torque_nonmonotone"][0]), geo_status=int(q["geo_status"][0]))
    return out


def presets_path() -> Path:
    return METRICS / "app_presets.json"
