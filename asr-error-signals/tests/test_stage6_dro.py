import numpy as np

from aes.confidence.estimators import fit_group_dro
from aes.probes.logreg import class_balanced_weights, fit_logreg


def test_f3_single_group_equals_pooled():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 10)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=2000) > 0.5).astype(int)
    f6, q = fit_group_dro(X, None, y, np.zeros(2000), 1e-3, 0.01, 20, 5, 0)
    f4 = fit_logreg(X, y, class_balanced_weights(y), 1e-3, max_iter=1000)
    assert np.allclose(f6.decision(X), f4.decision(X), atol=1e-3)
    assert q.tolist() == [1.0]


def test_dro_upweights_worse_group():
    rng = np.random.default_rng(1)
    n = 3000
    g = (np.arange(n) % 2).astype(str)
    X = rng.normal(size=(n, 5)).astype(np.float32)
    noise = np.where(g == "1", 2.0, 0.3)
    y = (X[:, 0] + rng.normal(size=n) * noise > 0).astype(int)
    _, q = fit_group_dro(X, None, y, g, 1e-3, 0.5, 50, 5, 0)
    assert q[1] > q[0]
