"""Common manifest schema and validation."""
from __future__ import annotations

import pandas as pd

from ..align.normalize import sentence_id as _sentence_id

COLUMNS = [
    "utt_id", "corpus", "speaker_id", "audio_path", "start_s", "end_s", "duration_s",
    "ref_text", "sentence_id", "split", "native", "first_language", "dialect_region",
    "gender", "age_band", "ethnicity", "is_child", "has_phone_annotation", "slot_spans",
]
CORPORA = ["l2arctic", "cmu_arctic", "cmu_arctic_ext", "saa", "sonos", "cv_matched", "fairspeech", "coraal", "edacc"]
EXTERNAL = {"fairspeech", "coraal", "edacc"}
PARALLEL = {"l2arctic", "cmu_arctic", "cmu_arctic_ext", "cv_matched", "saa"}
SPLITS = {"development", "confirmation", "external"}


def finalize(df: pd.DataFrame, corpus: str) -> pd.DataFrame:
    df = df.copy()
    df["corpus"] = corpus
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    if df["sentence_id"].isna().any():
        df["sentence_id"] = [_sentence_id(t, corpus) for t in df["ref_text"]]
    df["is_child"] = df["is_child"].fillna(False).astype(bool)
    df["has_phone_annotation"] = df["has_phone_annotation"].fillna(False).astype(bool)
    df["start_s"] = df["start_s"].astype(float)
    df["end_s"] = df["end_s"].astype(float)
    df["duration_s"] = df["duration_s"].astype(float)
    df["slot_spans"] = df["slot_spans"].apply(lambda v: v if isinstance(v, str) else None)
    df = df[COLUMNS].sort_values("utt_id").reset_index(drop=True)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    assert df["utt_id"].is_unique, "utt_id must be unique"
    assert set(df["split"].unique()) <= SPLITS, f"bad split values {set(df['split'].unique())}"
    assert df["ref_text"].notna().all(), "missing ref_text"
    spk_splits = df.groupby("speaker_id")["split"].nunique()
    bad = spk_splits[spk_splits > 1]
    assert bad.empty, f"speakers in more than one split: {list(bad.index)[:10]}"


def load_manifest(paths, corpus: str) -> pd.DataFrame:
    p = paths.manifests / f"{corpus}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Manifest {p} missing; run scripts/stage_0_manifests.py first")
    return pd.read_parquet(p)


def load_manifests(paths, corpora: list[str]) -> pd.DataFrame:
    return pd.concat([load_manifest(paths, c) for c in corpora], ignore_index=True)
