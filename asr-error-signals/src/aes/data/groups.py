"""Speaker-group definitions. Group labels are used only for sampling, loss weighting
and evaluation (ground rule 5); feature builders assert they never enter model inputs."""
from __future__ import annotations

import pandas as pd

SONOS_DIALECTS = ["Southern", "Western", "Inland North", "New England", "Mid Atlantic", "Midland",
                  "LatinX", "Asian"]


def assign_groups(man: pd.DataFrame, scheme: str) -> pd.Series:
    """Return a group label per manifest row (None = excluded from group analyses)."""
    if scheme == "native":
        return man["native"].map({True: "native", False: "nonnative"}).astype(object)
    if scheme == "l1":
        return man["first_language"].astype(object)
    if scheme == "sonos_dialect":
        g = man["dialect_region"].astype(object).where(~man["is_child"].astype(bool), None)
        return g
    if scheme == "sonos_children":
        return man["dialect_region"].astype(object).where(man["is_child"].astype(bool), None)
    if scheme == "gender":
        return man["gender"].astype(object)
    if scheme == "corpus_native":
        return man["corpus"] + ":" + man["native"].map({True: "native", False: "nonnative"}).astype(str)
    if scheme in man.columns:
        return man[scheme].astype(object)
    raise ValueError(f"unknown group scheme {scheme}")


def speaker_counts(df: pd.DataFrame, group_col: str = "group") -> pd.Series:
    return df.groupby(group_col)["speaker_id"].nunique()
