"""Construct simulation objects from an experiment configuration."""

from __future__ import annotations

from .config import Environment
from .sampling import EnvRanges


def environment(cfg: dict) -> Environment:
    e = cfg["environment"]
    return Environment(**{k: float(v) for k, v in e.items()})


def env_ranges(cfg: dict, **override) -> EnvRanges:
    r = dict(cfg["training_env_ranges"])
    r.update(override)
    return EnvRanges(W=tuple(r["W"]), torque_Nm=tuple(r["torque_Nm"]), k_log=tuple(r["k_log"]))
