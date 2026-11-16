import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aes.stats.bootstrap import bootstrap_ci, holm
from aes.stats.metrics import auprc, auroc, calibration


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = y + rng.normal(0, 1, 500)
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert abs(auprc(y, s) - average_precision_score(y, s)) < 1e-9


def test_calibration_perfect():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 200000)
    y = rng.uniform(size=p.size) < p
    slope, inter = calibration(y, p)
    assert abs(slope - 1) < 0.03 and abs(inter) < 0.03


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_bootstrap_deterministic():
    spk = np.repeat(np.arange(20), 10)
    v = np.random.default_rng(2).normal(size=200)
    a = bootstrap_ci(lambda ix: v[ix].mean(), spk, 200, 5)[:3]
    b = bootstrap_ci(lambda ix: v[ix].mean(), spk, 200, 5)[:3]
    assert a == b
