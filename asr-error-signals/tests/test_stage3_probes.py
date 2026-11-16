import numpy as np
import pandas as pd
import pytest

from aes.probes.features import build_features, permute_within_type
from aes.probes.logreg import class_balanced_weights, fit_logreg
from aes.stats.metrics import auroc


def _data(n=3000, d=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = (X @ w + rng.normal(size=n) > 1.0).astype(int)
    return X, y


def test_fit_reproducible_c3():
    X, y = _data()
    f1 = fit_logreg(X, y, class_balanced_weights(y), 1e-3)
    f2 = fit_logreg(X, y, class_balanced_weights(y), 1e-3)
    assert round(auroc(y, f1.decision(X)), 3) == round(auroc(y, f2.decision(X)), 3)
    assert np.allclose(f1.w, f2.w)


def test_fit_learns_signal():
    X, y = _data()
    f = fit_logreg(X, y, class_balanced_weights(y), 1e-4)
    assert auroc(y, f.decision(X)) > 0.9


def test_hash_term_learns_word_identity():
    rng = np.random.default_rng(0)
    words = rng.choice(["a", "b", "c", "d"], 4000)
    y = (words == "a").astype(int)
    df = pd.DataFrame({"word_norm": words, "word_freq": 1.0, "word_len": 1, "position_frac": 0.5, "is_name": False})
    X, hid, _ = build_features(df, "B-lex", None)
    f = fit_logreg(X, y, class_balanced_weights(y), 1e-4, hash_ids=hid, n_hash=65536)
    assert auroc(y, f.decision(X, hid)) > 0.99


def test_permute_within_type_keeps_type_rates():
    rng = np.random.default_rng(0)
    types = pd.Series(rng.choice(list("abcde"), 1000))
    y = rng.integers(0, 2, 1000)
    y2 = permute_within_type(y, types, 3)
    for t in "abcde":
        m = (types == t).to_numpy()
        assert y[m].sum() == y2[m].sum()
    assert (y != y2).any()


def test_group_columns_rejected():
    from aes.probes.features import assert_no_group_columns
    with pytest.raises(AssertionError):
        assert_no_group_columns(["conf_min", "group"])
