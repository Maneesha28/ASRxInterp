"""Probe protocol pieces shared by Stages 3, 4 and 6: penalty selection, speaker-disjoint
fitting, out-of-fold scores, and bootstrap metric rows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..io import hash_unit
from ..stats.bootstrap import bootstrap_ci, boot_p_two_sided, resample_indices
from ..stats.metrics import auprc, auroc, calibration, platt_apply, platt_fit
from .features import build_features
from .logreg import ProbeFit, class_balanced_weights, fit_logreg, group_balanced_weights


def assert_speaker_disjoint(train_spk, test_spk, what: str = "fit") -> None:
    ov = set(np.unique(train_spk)) & set(np.unique(test_spk))
    assert not ov, f"C1 violated in {what}: {len(ov)} speakers in train and test, e.g. {sorted(ov)[:5]}"


def speaker_folds(spk: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """k speaker-grouped folds (deterministic). Returns a fold id per row."""
    u = np.unique(spk)
    order = sorted(u, key=lambda s: hash_unit("fold", seed, s))
    fold_of = {s: i % k for i, s in enumerate(order)}
    return np.array([fold_of[s] for s in spk])


def inner_split(spk: np.ndarray, seed: int, frac: float = 0.2) -> np.ndarray:
    """Boolean mask of validation rows: ~frac of speakers (at least one), deterministic."""
    u = sorted(np.unique(spk), key=lambda s: hash_unit("inner", seed, s))
    n_val = max(1, int(round(frac * len(u))))
    if len(u) < 2:
        raise ValueError("need at least two speakers for an inner validation split")
    val = set(u[:n_val])
    return np.array([s in val for s in spk])


def train_weights(y: np.ndarray, groups: np.ndarray | None, group_balanced: bool) -> np.ndarray:
    w = class_balanced_weights(y)
    if group_balanced and groups is not None:
        g = pd.Series(groups).fillna("_none").to_numpy()
        w = w * group_balanced_weights(g)
    return w


@dataclass
class Fitted:
    fit: ProbeFit
    feature_set: str
    l2: float
    l2_table: dict


class ProbeTrainer:
    def __init__(self, cfg, device=None):
        self.cfg = cfg
        self.pc = cfg.probes
        self.device = device

    def _fit(self, X, hid, y, w, l2, init=None):
        return fit_logreg(X, y, w, l2, hash_ids=hid, n_hash=self.pc["n_hash"] if hid is not None else 0,
                          max_iter=self.pc["max_iter"], init=init, device=self.device)

    def select_l2(self, X, hid, y, w, spk, seed) -> tuple[float, dict]:
        val = inner_split(spk, seed)
        assert_speaker_disjoint(spk[~val], spk[val], "inner split")
        tab = {}
        for l2 in self.pc["l2_grid"]:
            f = self._fit(None if X is None else X[~val], None if hid is None else hid[~val], y[~val], w[~val], l2)
            s = f.decision(None if X is None else X[val], None if hid is None else hid[val])
            tab[l2] = auroc(y[val], s)
        finite = {k: v for k, v in tab.items() if not np.isnan(v)}
        best = max(finite, key=finite.get) if finite else self.pc["l2_grid"][len(self.pc["l2_grid"]) // 2]
        return float(best), tab

    def fit(self, df: pd.DataFrame, feature_set: str, H: np.ndarray | None, y: np.ndarray | None = None,
            group_balanced: bool = False, l2: float | None = None, seed: int | None = None) -> Fitted:
        seed = self.cfg.seed if seed is None else seed
        y = df["y"].to_numpy() if y is None else y
        X, hid, _ = build_features(df, feature_set, H, self.pc["n_hash"])
        w = train_weights(y, df["group"].to_numpy() if "group" in df else None, group_balanced)
        spk = df["spk"].to_numpy()
        tab = {}
        if l2 is None:
            l2, tab = self.select_l2(X, hid, y, w, spk, seed)
        f = self._fit(X, hid, y, w, l2)
        return Fitted(f, feature_set, l2, tab)

    def score(self, fitted: Fitted, df: pd.DataFrame, H: np.ndarray | None) -> np.ndarray:
        X, hid, _ = build_features(df, fitted.feature_set, H, self.pc["n_hash"])
        return fitted.fit.decision(X, hid)

    def fit_score(self, train: pd.DataFrame, test: pd.DataFrame, feature_set: str, H_tr, H_te,
                  y_train=None, group_balanced=False, l2=None, what="fit") -> tuple[Fitted, np.ndarray]:
        assert_speaker_disjoint(train["spk"], test["spk"], what)
        f = self.fit(train, feature_set, H_tr, y=y_train, group_balanced=group_balanced, l2=l2)
        return f, self.score(f, test, H_te)

    def oof_scores(self, df: pd.DataFrame, feature_set: str, H, l2: float, group_balanced=False,
                   k: int | None = None) -> np.ndarray:
        k = k or self.pc["n_folds"]
        spk = df["spk"].to_numpy()
        k = min(k, len(np.unique(spk)))
        folds = speaker_folds(spk, k, self.cfg.seed)
        out = np.full(len(df), np.nan)
        for f in range(k):
            te = folds == f
            tr = ~te
            fit, s = self.fit_score(df[tr], df[te], feature_set, None if H is None else H[tr],
                                    None if H is None else H[te], group_balanced=group_balanced, l2=l2,
                                    what=f"oof fold {f}")
            out[te] = s
        return out


# ---------------------------------------------------------------- metric rows
def metric_rows(base: dict, y: np.ndarray, s: np.ndarray, spk: np.ndarray, groups: np.ndarray | None,
                n_boot: int, seed: int, platt: tuple[float, float] | None = None) -> list[dict]:
    """AUROC, AUPRC (+ calibration slope/intercept if platt given) pooled and per group."""
    rows = []
    sets = [("pooled", np.ones(len(y), bool))]
    if groups is not None:
        for g in sorted(pd.Series(groups).dropna().unique()):
            sets.append((str(g), groups == g))
    for name, m in sets:
        yy, ss, sp = y[m], s[m], spk[m]
        common = {**base, "test_group": name, "n_words": int(m.sum()), "n_errors": int(yy.sum()),
                  "n_speakers": int(len(np.unique(sp)))}
        strata = groups[m] if (groups is not None and name == "pooled") else None
        for mname, fn in (("auroc", auroc), ("auprc", auprc)):
            pt, lo, hi, _ = bootstrap_ci(lambda ix: fn(yy[ix], ss[ix]), sp, n_boot, seed, strata)
            rows.append({**common, "metric": mname, "value": pt, "ci_lo": lo, "ci_hi": hi})
        if platt is not None:
            p = platt_apply(ss, platt)

            def cal(ix, k):
                return calibration(yy[ix], p[ix])[k]
            for k, mname in ((0, "cal_slope"), (1, "cal_intercept")):
                pt, lo, hi, _ = bootstrap_ci(lambda ix: cal(ix, k), sp, n_boot, seed, strata)
                rows.append({**common, "metric": mname, "value": pt, "ci_lo": lo, "ci_hi": hi})
    return rows


def paired_diff_rows(base: dict, y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, spk: np.ndarray,
                     groups: np.ndarray | None, n_boot: int, seed: int, metric=auroc, mname="auroc_diff") -> list[dict]:
    """metric(s_a) - metric(s_b) with paired speaker-clustered resamples."""
    rows = []
    sets = [("pooled", np.ones(len(y), bool))]
    if groups is not None:
        for g in sorted(pd.Series(groups).dropna().unique()):
            sets.append((str(g), groups == g))
    for name, m in sets:
        yy, a, b, sp = y[m], s_a[m], s_b[m], spk[m]
        strata = groups[m] if (groups is not None and name == "pooled") else None
        pt, lo, hi, dist = bootstrap_ci(lambda ix: metric(yy[ix], a[ix]) - metric(yy[ix], b[ix]), sp, n_boot, seed,
                                        strata)
        rows.append({**base, "test_group": name, "metric": mname, "value": pt, "ci_lo": lo, "ci_hi": hi,
                     "p_boot": boot_p_two_sided(dist), "n_words": int(m.sum()), "n_errors": int(yy.sum()),
                     "n_speakers": int(len(np.unique(sp)))})
    return rows
