"""Stage 4 machinery: equalized group training sets, transfer matrix with joint bootstrap,
noise/rotation decomposition, geometry, shift and distance."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..io import hash_unit
from ..stats.bootstrap import _speaker_index
from ..stats.metrics import auroc, calibration, flag_stats, platt_apply, platt_fit


def equalized_training_sets(dev: pd.DataFrame, groups: list[str], seed: int) -> tuple[dict[str, np.ndarray], int, int]:
    """Row positions (into dev) per group with equal numbers of wrong and correct words
    (the smallest group's counts)."""
    n_w = min(int(((dev.group == g) & (dev.y == 1)).sum()) for g in groups)
    n_c = min(int(((dev.group == g) & (dev.y == 0)).sum()) for g in groups)
    out = {}
    key = np.array([hash_unit("eq", seed, u, w) for u, w in zip(dev.utt_id, dev.word_idx)])
    for g in groups:
        sel = []
        for yv, n in ((1, n_w), (0, n_c)):
            idx = np.flatnonzero(((dev.group == g) & (dev.y == yv)).to_numpy())
            sel.append(idx[np.argsort(key[idx])[:n]])
        out[g] = np.sort(np.concatenate(sel))
    sizes = {g: len(v) for g, v in out.items()}
    assert len(set(sizes.values())) == 1, f"D1 violated: unequal training sizes {sizes}"
    return out, n_w, n_c


def transfer_bootstrap(scores: dict[tuple[str, str], np.ndarray], tests: dict[str, pd.DataFrame], groups: list[str],
                       n_boot: int, seed: int):
    """Point T matrix and bootstrap distribution of T (resampling each test group's speakers)."""
    G = len(groups)
    T = np.full((G, G), np.nan)
    for a, gi in enumerate(groups):
        for b, gj in enumerate(groups):
            T[a, b] = auroc(tests[gj].y.to_numpy(), scores[(gi, gj)])
    clusters = {g: _speaker_index(tests[g].spk.to_numpy()) for g in groups}
    rng = np.random.default_rng(seed)
    dist = np.full((n_boot, G, G), np.nan)
    for r in range(n_boot):
        ix = {}
        for g in groups:
            cl = clusters[g]
            pick = rng.integers(0, len(cl), len(cl))
            ix[g] = np.concatenate([cl[k] for k in pick])
        for a, gi in enumerate(groups):
            for b, gj in enumerate(groups):
                yy = tests[gj].y.to_numpy()[ix[gj]]
                dist[r, a, b] = auroc(yy, scores[(gi, gj)][ix[gj]])
    return T, dist


def ci(d: np.ndarray) -> tuple[float, float]:
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def decomposition_rows(T: np.ndarray, dist: np.ndarray, groups: list[str], base: dict) -> list[dict]:
    rows = []
    for a, gi in enumerate(groups):
        for b, gj in enumerate(groups):
            if a == b:
                continue
            N = T[a, a] - T[b, b]
            R = T[b, b] - T[a, b]
            Nd = dist[:, a, a] - dist[:, b, b]
            Rd = dist[:, b, b] - dist[:, a, b]
            gap = T[a, a] - T[a, b]
            for name, v, d in (("T_ij", T[a, b], dist[:, a, b]), ("noise_N", N, Nd), ("rotation_R", R, Rd),
                               ("gap", gap, dist[:, a, a] - dist[:, a, b])):
                lo, hi = ci(d)
                rows.append({**base, "train_group": gi, "test_group": gj, "metric": name, "value": float(v),
                             "ci_lo": lo, "ci_hi": hi})
    for a, g in enumerate(groups):
        lo, hi = ci(dist[:, a, a])
        rows.append({**base, "train_group": g, "test_group": g, "metric": "T_ii", "value": float(T[a, a]),
                     "ci_lo": lo, "ci_hi": hi})
    return rows


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def diff_of_means(H: np.ndarray, y: np.ndarray) -> np.ndarray:
    return H[y == 1].astype(np.float64).mean(0) - H[y == 0].astype(np.float64).mean(0)


def shift_rows(fit_i, oof_i: np.ndarray, y_i: np.ndarray, s_ij: np.ndarray, y_j: np.ndarray,
               s_j_dev: np.ndarray | None, y_j_dev: np.ndarray | None, flag_rate: float, base: dict) -> list[dict]:
    """Platt on group i (OOF dev scores); threshold flagging `flag_rate` of group i's words;
    calibration intercept, flag and miss rates on group j; intercept-only refit on j's held-out words."""
    ok = ~np.isnan(oof_i)
    pl = platt_fit(oof_i[ok], y_i[ok])
    thr = float(np.quantile(oof_i[ok], 1 - flag_rate))
    p_j = platt_apply(s_ij, pl)
    slope, inter = calibration(y_j, p_j)
    fs = flag_stats(y_j, s_ij, thr)
    rows = [{**base, "metric": "cal_intercept", "value": inter}, {**base, "metric": "cal_slope", "value": slope},
            {**base, "metric": "flag_rate", "value": fs["flag_rate"]}, {**base, "metric": "miss_rate", "value": fs["miss_rate"]}]
    if s_j_dev is not None and len(s_j_dev) >= 10 and 0 < y_j_dev.sum() < len(y_j_dev):
        from scipy.special import logit
        from ..stats.metrics import _newton_logistic
        lp = logit(np.clip(platt_apply(s_j_dev, pl), 1e-7, 1 - 1e-7))
        delta = _newton_logistic(np.ones((len(lp), 1)), y_j_dev.astype(float), offset=lp)[0]
        pl2 = (pl[0], pl[1] + delta)
        _, inter2 = calibration(y_j, platt_apply(s_ij, pl2))
        closed = 1 - abs(inter2) / abs(inter) if inter and not np.isnan(inter) else float("nan")
        rows += [{**base, "metric": "cal_intercept_after_refit", "value": inter2},
                 {**base, "metric": "intercept_gap_closed", "value": closed},
                 {**base, "metric": "refit_n_words", "value": float(len(s_j_dev))}]
    return rows


def centroid_distance(E: np.ndarray, groups: np.ndarray, gi: str, gj: str) -> float:
    """Distance between group centroids scaled by the pooled within-group SD (per dimension),
    as RMS over dimensions."""
    a, b = E[groups == gi].astype(np.float64), E[groups == gj].astype(np.float64)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    var = ((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2)
    s = np.sqrt(np.maximum(var, 1e-12))
    return float(np.sqrt((((a.mean(0) - b.mean(0)) / s) ** 2).mean()))
