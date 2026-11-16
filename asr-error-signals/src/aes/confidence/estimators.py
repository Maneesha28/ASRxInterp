"""Stage 6 estimators S1-S7. None sees a group label as input; groups are used only for
sampling/loss weighting (S5-S7) and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.manifest import EXTERNAL
from ..probes.features import build_features
from ..probes.logreg import ProbeFit, class_balanced_weights, fit_logreg
from ..probes.protocol import ProbeTrainer
from ..stats.metrics import platt_apply, platt_fit


def assert_no_external(df: pd.DataFrame, what: str) -> None:
    bad = set(df["corpus"].unique()) & EXTERNAL
    assert not bad, f"F1 violated: external corpus {sorted(bad)} in {what}"


def dro_weights(y: np.ndarray, groups: np.ndarray, q: np.ndarray, gidx: np.ndarray) -> np.ndarray:
    """Sample weights so that sum over group g equals q[g], class-balanced within group."""
    w = np.zeros(len(y))
    for k in range(len(q)):
        m = gidx == k
        if m.any():
            cb = class_balanced_weights(y[m])
            w[m] = q[k] * cb / cb.sum()
    return w


def fit_group_dro(X, hid, y, groups, l2, step, outer, inner, n_hash, device=None) -> tuple[ProbeFit, np.ndarray]:
    """Worst-group objective: exponentiated-gradient updates of per-group weights q (step `step`),
    alternating with warm-started L-BFGS on the q-weighted loss. With one group this is the
    pooled class-balanced fit (F3)."""
    u, gidx = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    q = np.ones(len(u)) / len(u)
    fit = fit_logreg(X, y, dro_weights(y, groups, q, gidx), l2, hash_ids=hid, n_hash=n_hash, max_iter=inner * 4,
                     device=device)
    for _ in range(outer):
        s = fit.decision(X, hid)
        p = 1 / (1 + np.exp(-s))
        ll = -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
        loss_g = np.array([np.average(ll[gidx == k], weights=class_balanced_weights(y[gidx == k]))
                           for k in range(len(u))])
        q = q * np.exp(step * loss_g)
        q = q / q.sum()
        fit = fit_logreg(X, y, dro_weights(y, groups, q, gidx), l2, hash_ids=hid, n_hash=n_hash, max_iter=inner,
                         init=fit, device=device, mean=fit.mean, std=fit.std)
    return fit, q


@dataclass
class Estimator:
    sid: str
    kind: str              # conf | logreg
    feature_set: str | None
    fit: ProbeFit | None = None
    platt: tuple[float, float] | None = None
    q: np.ndarray | None = None

    def raw(self, df: pd.DataFrame, H, n_hash: int) -> np.ndarray:
        if self.kind == "conf":
            return -df["conf_min"].to_numpy(dtype=float)
        X, hid, _ = build_features(df, self.feature_set, H, n_hash)
        return self.fit.decision(X, hid)

    def prob_wrong(self, df, H, n_hash) -> np.ndarray:
        r = self.raw(df, H, n_hash)
        if self.sid == "S1":
            return 1 - df["conf_min"].to_numpy(dtype=float)
        return platt_apply(r, self.platt)


def train_estimators(cfg, train: pd.DataFrame, H_tr, calib: pd.DataFrame, H_cal, l2_probe=None, log=print):
    """Fit S1-S7 on `train` (development speakers), Platt calibrators on `calib`
    (held-out development speakers)."""
    assert_no_external(train, "training loader")
    assert_no_external(calib, "calibration loader")
    cc = cfg.confidence
    tr = ProbeTrainer(cfg)
    n_hash = cfg.probes["n_hash"]
    g_tr = (train["corpus"] + ":" + train["group"].astype(str)).to_numpy()
    ests = {"S1": Estimator("S1", "conf", None), "S2": Estimator("S2", "conf", None)}
    f3 = tr.fit(train, "B-out", None)
    ests["S3"] = Estimator("S3", "logreg", "B-out", f3.fit)
    f4 = tr.fit(train, "probe", H_tr, l2=l2_probe)
    ests["S4"] = Estimator("S4", "logreg", "probe", f4.fit)
    f5 = tr.fit(train, "probe", H_tr, group_balanced=True, l2=f4.l2)
    ests["S5"] = Estimator("S5", "logreg", "probe", f5.fit)
    X, hid, _ = build_features(train, "probe", H_tr, n_hash)
    y = train["y"].to_numpy()
    f6, q6 = fit_group_dro(X, hid, y, g_tr, f4.l2, cc["dro_step"], cc["dro_outer_iters"], cc["dro_inner_iters"], n_hash)
    ests["S6"] = Estimator("S6", "logreg", "probe", f6, q=q6)
    l2_7 = tr.fit(train, "probe+B-out", H_tr).l2
    X7, hid7, _ = build_features(train, "probe+B-out", H_tr, n_hash)
    f7, q7 = fit_group_dro(X7, hid7, y, g_tr, l2_7, cc["dro_step"], cc["dro_outer_iters"], cc["dro_inner_iters"], n_hash)
    ests["S7"] = Estimator("S7", "logreg", "probe+B-out", f7, q=q7)
    yc = calib["y"].to_numpy()
    for sid, e in ests.items():
        if sid == "S1":
            continue
        e.platt = platt_fit(e.raw(calib, H_cal, n_hash), yc)
    log(f"[6] trained S1-S7; DRO group weights S6={np.round(q6, 3)} S7={np.round(q7, 3)}")
    return ests, f4.l2
