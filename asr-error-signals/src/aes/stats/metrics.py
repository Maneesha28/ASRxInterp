"""Metrics: AUROC, AUPRC, Platt scaling, calibration slope/intercept, flag rates."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC with the positive class y == 1 (here: word is wrong). Ties get half credit."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_within_type(y: np.ndarray, s: np.ndarray, types) -> float:
    """Word-count-weighted mean of per-type AUROC over types that have both classes.
    Measures discrimination among occurrences of the same word only."""
    import pandas as pd
    codes, _ = pd.factorize(pd.Series(list(types)))
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(codes, kind="mergesort")
    num = den = 0.0
    for idx in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        a = auroc(y[idx], s[idx])
        if not np.isnan(a):
            num += a * len(idx)
            den += len(idx)
    return float(num / den) if den else float("nan")


def auprc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (step-wise area under the precision-recall curve)."""
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    yt = y[o]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    return float((prec * yt).sum() / yt.sum())


def _newton_logistic(X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None, iters: int = 50,
                     ridge: float = 1e-8) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if offset is None else offset
    for _ in range(iters):
        p = expit(X @ beta + off)
        g = X.T @ (y - p)
        W = p * (1 - p)
        Hm = (X * W[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def platt_fit(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """p = sigmoid(a*s + b)."""
    X = np.column_stack([s, np.ones_like(s)])
    a, b = _newton_logistic(X, y.astype(float))
    return float(a), float(b)


def platt_apply(s: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return expit(ab[0] * s + ab[1])


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration slope (logistic regression of y on logit p) and calibration-in-the-large
    intercept (intercept with logit p as offset). Perfect calibration: slope 1, intercept 0."""
    y = y.astype(float)
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan"), float("nan")
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    slope = _newton_logistic(np.column_stack([lp, np.ones_like(lp)]), y)[0]
    inter = _newton_logistic(np.ones((len(y), 1)), y, offset=lp)[0]
    return float(slope), float(inter)


def flag_stats(y: np.ndarray, s: np.ndarray, thr: float) -> dict[str, float]:
    """Flag words with score >= thr (score = evidence of error)."""
    f = s >= thr
    y = y.astype(bool)
    return {
        "flag_rate": float(f.mean()) if len(f) else float("nan"),
        "error_catch": float(f[y].mean()) if y.any() else float("nan"),
        "miss_rate": float((~f[y]).mean()) if y.any() else float("nan"),
        "correct_flagged": float(f[~y].mean()) if (~y).any() else float("nan"),
    }
