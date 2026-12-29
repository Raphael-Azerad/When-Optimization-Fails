"""Run the complete pipeline for one configuration.

    python experiments/reproduce_results.py --config configs/quick.yaml   # smoke test, a few minutes
    python experiments/reproduce_results.py --config configs/full.yaml    # reported results, ~1 h on 8 cores

Outputs of the quick configuration go to artifacts/quick/ and must not be reported as findings.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["generate_datasets.py", "train_models.py", "optimization_budget.py", "robustness.py", "diagnostics.py",
         "make_figures.py", "report.py"]


def main(cfg: str, start: str | None) -> None:
    steps = STEPS[STEPS.index(start):] if start else STEPS
    for s in steps:
        t0 = time.perf_counter()
        print(f"==> {s}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "experiments" / s), "--config", cfg], check=True, cwd=ROOT)
        print(f"    {s} finished in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    ap.add_argument("--from", dest="start", choices=STEPS, help="resume from this step")
    a = ap.parse_args()
    main(a.config, a.start)
