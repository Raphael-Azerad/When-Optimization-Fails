"""Generate the deterministic training and evaluation datasets.

Usage:  python experiments/generate_datasets.py --config configs/full.yaml
Outputs parquet tables in data/generated/<config>/ and a manifest with seeds,
sizes, rejection statistics and timings in artifacts/.../metrics/.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from wof.config import Losses
from wof.features import design_frame, reference_labels
from wof.io import artifact_dir, data_dir, load_config, save_json
from wof.sampling import sample_admissible
from wof.setup import env_ranges, environment


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    env = environment(cfg)
    ds = cfg["datasets"]
    S = int(cfg["seed"])
    out = data_dir(cfg)
    manifest: dict = {"config": cfg["_name"], "seed": S, "sets": {}}

    def build(name, n, seed, ranges, accept=None, losses=None):
        t0 = time.perf_counter()
        d, stats = sample_admissible(n, env, seed, env_ranges=ranges, accept=accept)
        t1 = time.perf_counter()
        df = design_frame(d, losses)
        t2 = time.perf_counter()
        df.to_parquet(out / f"{name}.parquet", index=False)
        manifest["sets"][name] = {
            "n": n, "seed": seed, "sampling_seconds": t1 - t0, "label_and_feature_seconds": t2 - t1, **stats,
            "ref_status_counts": {int(k): int(v) for k, v in zip(*np.unique(df["ref_status"], return_counts=True))},
        }
        print(f"{name:22s} n={n:6d}  {t2 - t0:6.1f}s  accepted={stats['accepted_fraction_of_box']:.3f}")
        return df

    rng_train = env_ranges(cfg)
    build("train", ds["n_train"], S + 1, rng_train)
    test = build("test_iid", ds["n_test"], S + 2, rng_train)
    build("test_extrap_r", ds["n_test"], S + 3, rng_train, accept=lambda g: g["r"] > ds["holdout_r_min"])
    build("test_combo", ds["n_test"], S + 4, rng_train,
          accept=lambda g: (g["r"] > ds["combo_r_min"]) & (g["L"] < ds["combo_L_max"]))
    build("test_env_k", ds["n_test"], S + 5, env_ranges(cfg, k_log=ds["env_k_test"]))
    build("test_env_tau", ds["n_test"], S + 6, env_ranges(cfg, torque_Nm=ds["env_tau_test"]))

    # Exp E3: identical inputs, labels from a reference with unobserved, larger friction.
    from wof.features import arrays_from_frame

    d = arrays_from_frame(test, env.theta0, env.theta_max, env.N_cap, env.entry_clearance)
    hidden = Losses(**{**Losses().as_dict(), **ds["hidden_losses"]})
    lab = reference_labels(d, hidden)
    hid = test.copy()
    for c in lab.columns:
        hid[c] = lab[c].to_numpy()
    hid.to_parquet(out / "test_hidden_friction.parquet", index=False)
    manifest["sets"]["test_hidden_friction"] = {"same_inputs_as": "test_iid", "losses": hidden.as_dict()}
    manifest["reference_losses"] = Losses().as_dict()
    save_json(manifest, artifact_dir(cfg, "metrics") / "dataset_manifest.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    main(ap.parse_args().config)
