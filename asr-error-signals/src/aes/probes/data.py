"""Load the word table joined with manifest metadata and hidden states."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..acts.store import available_layers, load_layer
from ..config import Config
from ..data.groups import assign_groups
from ..data.manifest import load_manifests
from ..decode.driver import load_stage1

META = ["utt_id", "spk", "split", "group", "sentence_id", "native", "gender", "is_child", "first_language",
        "dialect_region", "has_phone_annotation", "audio_path"]


def load_analysis(cfg: Config, corpora: list[str] | None = None, model_tag: str | None = None,
                  scheme: str | None = None) -> pd.DataFrame:
    corpora = corpora or cfg.corpora
    words, _, _, _ = load_stage1(cfg, corpora, model_tag)
    man = load_manifests(cfg.paths, corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    man["group"] = assign_groups(man, scheme or cfg.group_scheme)
    df = words.merge(man[META], on="utt_id", how="left", validate="many_to_one")
    assert df["spk"].notna().all(), "word rows without manifest entries"
    df["y"] = (1 - df["label"]).astype(int)  # positive class = wrong
    df["row"] = np.arange(len(df))
    return df


def attach_hidden(cfg: Config, df: pd.DataFrame, layer: int, state: str, tier: str = "fixed",
                  model_tag: str | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (subset of df that has stored states, matching float32 matrix)."""
    mt = model_tag or cfg.model_tag
    parts_df, parts_h = [], []
    for c in df["corpus"].unique():
        idx, H = load_layer(cfg.paths.acts, mt, c, layer, state, tier)
        if len(idx) == 0:
            continue
        idx = idx.assign(_hrow=np.arange(len(idx)))
        sub = df[df.corpus == c].merge(idx, on=["utt_id", "word_idx"], how="inner")
        parts_df.append(sub)
        parts_h.append(np.asarray(H[sub["_hrow"].to_numpy()], dtype=np.float32))
    if not parts_df:
        raise FileNotFoundError(f"no stored hidden states for layer {layer} state {state} tier {tier}")
    out = pd.concat(parts_df, ignore_index=True).drop(columns="_hrow")
    return out, np.concatenate(parts_h, 0)


def stored_layers(cfg: Config, tier: str = "fixed", model_tag: str | None = None) -> dict[str, list[int]]:
    return available_layers(cfg.paths.acts, model_tag or cfg.model_tag, cfg.corpora[0], tier)
