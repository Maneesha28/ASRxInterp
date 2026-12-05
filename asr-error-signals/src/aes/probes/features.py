"""Feature sets for probes and baselines. Group, speaker and corpus labels never enter a
feature matrix (ground rule 5; acceptance test F2 asserts this by column name)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .logreg import hash_words

B_OUT = ["conf_min", "conf_mean", "conf_last", "ent_mean", "ent_max", "margin_min", "n_tokens"]
B_LEX = ["word_freq", "word_len", "position_frac", "is_name"]
B_AC = ["utt_duration", "speech_rate", "snr_est"]
FORBIDDEN = {"group", "speaker_id", "spk", "corpus", "split", "native", "first_language", "dialect_region",
             "gender", "age_band", "ethnicity", "is_child", "label", "y", "error_type", "ref_word", "ref_idx"}

FEATURE_SETS = {
    "probe": (True, [], False),
    "B-out": (False, B_OUT, False),
    "B-lex": (False, B_LEX, True),
    "B-ac": (False, B_AC, False),
    "B-all": (False, B_OUT + B_LEX + B_AC, True),
    "probe+B-out": (True, B_OUT, False),
    "probe+B-all": (True, B_OUT + B_LEX + B_AC, True),
    "control": (True, [], False),
}

# Extra feature sets for Stage 7b only (kept out of FEATURE_SETS, which Stage 3 loops over).
# "B-lexout" = output confidence + lexical features + hashed word identity: the baseline that
# controls for "some words are often wrong".
EXTRA_FEATURE_SETS = {
    "B-lexout": (False, B_OUT + B_LEX, True),
    "probe+B-lexout": (True, B_OUT + B_LEX, True),
}


def assert_no_group_columns(cols: list[str]) -> None:
    bad = FORBIDDEN & set(cols)
    assert not bad, f"F2/rule 5 violated: forbidden columns in features: {sorted(bad)}"


def build_features(df: pd.DataFrame, feature_set: str, H: np.ndarray | None,
                   n_hash: int = 65536) -> tuple[np.ndarray | None, np.ndarray | None, list[str]]:
    use_h, cols, use_hash = FEATURE_SETS[feature_set] if feature_set in FEATURE_SETS \
        else EXTRA_FEATURE_SETS[feature_set]
    assert_no_group_columns(cols)
    parts, names = [], []
    if use_h:
        assert H is not None and len(H) == len(df), "hidden-state matrix missing or misaligned"
        parts.append(np.asarray(H, dtype=np.float32))
        names += [f"h{i}" for i in range(H.shape[1])]
    if cols:
        parts.append(df[cols].astype(float).to_numpy(np.float32))
        names += cols
    X = np.concatenate(parts, 1) if parts else None
    hid = hash_words(df["word_norm"]) % n_hash if use_hash else None
    return X, hid, names


def permute_within_type(y: np.ndarray, word_types: pd.Series, seed: int) -> np.ndarray:
    """Control task: shuffle labels among occurrences of the same word type."""
    rng = np.random.default_rng(seed)
    y2 = y.copy()
    codes, _ = pd.factorize(word_types)
    order = np.argsort(codes, kind="mergesort")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) > 1:
            y2[idx] = y[rng.permutation(idx)]
    return y2
