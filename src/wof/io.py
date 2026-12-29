"""Configuration loading and project paths."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text())
    cfg["_name"] = path.stem
    return cfg


def data_dir(cfg: dict) -> Path:
    p = ROOT / "data" / "generated" / cfg["_name"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def artifact_dir(cfg: dict, kind: str) -> Path:
    """artifacts/<kind>/ for the full run; artifacts/<config>/<kind>/ for others."""
    base = ROOT / "artifacts" if cfg["_name"] == "full" else ROOT / "artifacts" / cfg["_name"]
    p = base / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, cls=_Enc))


def load_json(path: Path):
    return json.loads(Path(path).read_text())
