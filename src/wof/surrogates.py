"""Learned surrogates of the reference grip force.

Every surrogate predicts the reference grip force N (newtons) from columns of
a feature table built by `wof.features`.  Outputs are clipped to the physical
interval [0, N_cap] for *every* model, analytical or learned, so no method
gains from an unphysical prediction.

Model families
--------------
* ``gbdt``  scikit-learn HistGradientBoostingRegressor (strong tabular baseline)
* ``mlp``   fully connected network (PyTorch)
* ``calibrated``  three-coefficient least-squares correction of Model B*:
             N = N_B* (a + b / |J_end| + c |tan phi_end|).  It encodes only the
             generic engineering knowledge that losses grow near toggle and at
             steep rod angles, not the reference friction model itself.

Target modes
------------
* ``direct``    learn N itself
* ``residual``  learn N - base, where base is an analytical column (N_Bstar or N_B)

Preprocessing statistics are fitted on the training part only.  Persisted MLPs
are plain tensors (``state_dict``) plus a JSON description, loaded with
``torch.load(weights_only=True)``; no pickled Python objects are ever loaded.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from .features import FEATURE_SETS, LABEL

N_CAP_DEFAULT = 30.0


@dataclass
class SurrogateSpec:
    name: str
    family: str  # "mlp" | "gbdt"
    features: str  # key of FEATURE_SETS
    target: str = "direct"  # "direct" | "residual"
    base: str | None = None  # base column for residual target
    hidden: tuple[int, ...] = (128, 128, 64, 32)
    activation: str = "silu"
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_steps: int = 30000
    eval_every: int = 200
    patience: int = 15
    val_fraction: float = 0.2
    label: str = LABEL  # target column (reference grip force by default)
    extra: tuple[str, ...] = ()  # additional input columns beyond the feature set


# The deliberately small model zoo compared throughout the project.
ZOO: dict[str, SurrogateSpec] = {
    "GBDT (raw)": SurrogateSpec("GBDT (raw)", "gbdt", "raw"),
    "GBDT (physics)": SurrogateSpec("GBDT (physics)", "gbdt", "phys"),
    "NN (raw)": SurrogateSpec("NN (raw)", "mlp", "raw"),
    "NN (physics features)": SurrogateSpec("NN (physics features)", "mlp", "phys"),
    "NN residual on B*": SurrogateSpec("NN residual on B*", "mlp", "full", "residual", "N_Bstar"),
    "Calibrated B* (3 coefficients)": SurrogateSpec("Calibrated B* (3 coefficients)", "calibrated", "full"),
}
# Ablation: residual relative to the weaker corrected model B.
ABLATIONS: dict[str, SurrogateSpec] = {
    "NN residual on B": SurrogateSpec("NN residual on B", "mlp", "phys", "residual", "N_B"),
}


def split_train_val(n: int, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(10, int(round(frac * n)))
    return perm[n_val:], perm[:n_val]


def _mlp(n_in: int, hidden: tuple[int, ...], activation: str) -> nn.Sequential:
    act = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh}[activation]
    layers: list[nn.Module] = []
    prev = n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), act()]
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


@dataclass
class Surrogate:
    spec: SurrogateSpec
    N_cap: float = N_CAP_DEFAULT
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None
    y_mean: float = 0.0
    y_std: float = 1.0
    history: dict = field(default_factory=dict)
    fit_seconds: float = 0.0
    model: object = None

    # ---------------------------------------------------------------- data
    @property
    def columns(self) -> list[str]:
        return list(FEATURE_SETS[self.spec.features]) + list(self.spec.extra)

    def _base(self, df: pd.DataFrame) -> np.ndarray:
        if self.spec.target == "residual":
            return df[self.spec.base].to_numpy(np.float64)
        return np.zeros(len(df))

    def _target(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.spec.label].to_numpy(np.float64) - self._base(df)

    # ---------------------------------------------------------------- fit
    def fit(self, df: pd.DataFrame, seed: int) -> Surrogate:
        t0 = time.perf_counter()
        tr, va = split_train_val(len(df), self.spec.val_fraction, seed)
        X = df[self.columns].to_numpy(np.float64)
        y = self._target(df)
        if self.spec.family == "calibrated":
            A = self._calib_design(df)
            self.model = np.linalg.lstsq(A, y, rcond=None)[0]  # uses all n samples; no tuning needed
        elif self.spec.family == "gbdt":
            self._fit_gbdt(X, y, tr, va, seed)
        else:
            self._fit_mlp(X, y, tr, va, seed)
        self.fit_seconds = time.perf_counter() - t0
        return self

    @staticmethod
    def _calib_design(df: pd.DataFrame) -> np.ndarray:
        n = df["N_Bstar"].to_numpy(np.float64)
        jend = np.maximum(df["Bstar_absJ_end"].to_numpy(np.float64), 1e-3)
        return np.stack([n, n / jend, n * np.abs(np.tan(df["phi_end"].to_numpy(np.float64)))], axis=1)

    def _fit_gbdt(self, X, y, tr, va, seed):
        # Early stopping uses our own validation split (never test data).
        best, best_it = np.inf, 0
        m = HistGradientBoostingRegressor(
            max_iter=1000, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=min(20, max(2, len(tr) // 20)),
            l2_regularization=1e-3, early_stopping=False, random_state=seed,
        )
        m.fit(X[tr], y[tr])
        val_curve = [float(np.mean((p - y[va]) ** 2)) for p in m.staged_predict(X[va])]
        best_it = int(np.argmin(val_curve)) + 1
        best = val_curve[best_it - 1]
        m.set_params(max_iter=best_it)
        m.fit(X[tr], y[tr])
        self.model = m
        self.history = {"val_mse_by_iter": val_curve[:: max(1, len(val_curve) // 200)], "best_iter": best_it,
                        "best_val_mse": best}

    def _fit_mlp(self, X, y, tr, va, seed):
        torch.manual_seed(seed)
        s = self.spec
        self.x_mean = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        # A column that is (near-)constant in the training data must not be divided by ~0:
        # an unseen value would otherwise become an enormous input (found for rare indicators).
        self.x_std = np.where(sd > 1e-6, sd, 1.0)
        self.y_mean = float(y[tr].mean())
        self.y_std = float(y[tr].std() + 1e-8)
        Xt = torch.tensor((X - self.x_mean) / self.x_std, dtype=torch.float32)
        yt = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)[:, None]
        net = _mlp(X.shape[1], s.hidden, s.activation)
        opt = torch.optim.AdamW(net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        g = torch.Generator().manual_seed(seed)
        tr_t, va_t = torch.tensor(tr), torch.tensor(va)
        bs = int(min(s.batch_size, len(tr)))
        best, best_state, bad, step = np.inf, None, 0, 0
        hist = {"step": [], "train_mse": [], "val_mse": []}
        run = 0.0
        while step < s.max_steps:
            perm = tr_t[torch.randperm(len(tr_t), generator=g)]
            for i in range(0, len(perm) - bs + 1, bs):
                idx = perm[i: i + bs]
                loss = nn.functional.mse_loss(net(Xt[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                lv = loss.item()
                run = 0.98 * run + 0.02 * lv if step else lv
                step += 1
                if step % s.eval_every == 0:
                    with torch.no_grad():
                        v = float(nn.functional.mse_loss(net(Xt[va_t]), yt[va_t]))
                    hist["step"].append(step)
                    hist["train_mse"].append(run)
                    hist["val_mse"].append(v)
                    sched.step(v)
                    if v < best - 1e-7:
                        best, bad = v, 0
                        best_state = {k: t.clone() for k, t in net.state_dict().items()}
                    else:
                        bad += 1
                if bad >= s.patience or step >= s.max_steps:
                    break
            if bad >= s.patience:
                break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        hist["best_val_mse"] = best
        hist["steps"] = step
        self.model = net
        self.history = hist

    # ---------------------------------------------------------------- predict
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.columns].to_numpy(np.float64)
        if self.spec.family == "calibrated":
            raw = self._calib_design(df) @ self.model
        elif self.spec.family == "gbdt":
            raw = self.model.predict(X)
        else:
            with torch.no_grad():
                Xt = torch.tensor((X - self.x_mean) / self.x_std, dtype=torch.float32)
                raw = np.concatenate([self.model(Xt[i: i + 65536]).numpy()[:, 0] for i in range(0, len(Xt), 65536)])
                raw = raw.astype(np.float64) * self.y_std + self.y_mean
        return np.clip(raw + self._base(df), 0.0, self.N_cap)

    # ---------------------------------------------------------------- persistence (MLP only)
    def save(self, path: Path) -> None:
        if self.spec.family != "mlp":
            raise ValueError("Only MLPs are persisted; GBDTs are refitted deterministically")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path.with_suffix(".pt"))
        meta = {
            "spec": asdict(self.spec), "N_cap": self.N_cap,
            "x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
            "y_mean": self.y_mean, "y_std": self.y_std, "fit_seconds": self.fit_seconds,
            "best_val_mse": self.history.get("best_val_mse"), "steps": self.history.get("steps"),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, path: Path) -> Surrogate:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        spec_d = meta["spec"]
        spec_d["hidden"] = tuple(spec_d["hidden"])
        spec_d["extra"] = tuple(spec_d.get("extra", ()))
        spec = SurrogateSpec(**spec_d)
        s = cls(spec=spec, N_cap=meta["N_cap"], x_mean=np.array(meta["x_mean"]), x_std=np.array(meta["x_std"]),
                y_mean=meta["y_mean"], y_std=meta["y_std"], fit_seconds=meta["fit_seconds"])
        net = _mlp(len(s.x_mean), spec.hidden, spec.activation)
        net.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
        net.eval()
        s.model = net
        return s
