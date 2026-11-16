"""Speaker-clustered bootstrap (the speaker is the unit of resampling)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def _speaker_index(spk: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(spk, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, bounds)


def resample_indices(spk: np.ndarray, n_boot: int, seed: int, strata: np.ndarray | None = None):
    """Yield index arrays for speaker-clustered resamples (stratified by `strata` if given,
    so every stratum keeps its number of speakers)."""
    rng = np.random.default_rng(seed)
    if strata is None:
        groups = {None: _speaker_index(spk)}
    else:
        groups = {}
        for g in np.unique(strata):
            m = np.flatnonzero(strata == g)
            groups[g] = [m[ix] for ix in _speaker_index(spk[m])]
    for _ in range(n_boot):
        parts = []
        for clusters in groups.values():
            pick = rng.integers(0, len(clusters), len(clusters))
            parts += [clusters[k] for k in pick]
        yield np.concatenate(parts) if parts else np.zeros(0, int)


def bootstrap_ci(fn: Callable[[np.ndarray], float], spk: np.ndarray, n_boot: int, seed: int,
                 strata: np.ndarray | None = None, alpha: float = 0.05) -> tuple[float, float, float, np.ndarray]:
    """Point estimate, percentile CI, and the bootstrap distribution of fn(indices)."""
    point = fn(np.arange(len(spk)))
    dist = np.array([fn(ix) for ix in resample_indices(spk, n_boot, seed, strata)], dtype=float)
    d = dist[~np.isnan(dist)]
    if len(d) == 0:
        return point, float("nan"), float("nan"), dist
    return point, float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)), dist


def boot_p_two_sided(dist: np.ndarray) -> float:
    d = dist[~np.isnan(dist)]
    if len(d) == 0:
        return float("nan")
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaNs passed through)."""
    p = np.array(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        out[i] = running
    return out.tolist()
