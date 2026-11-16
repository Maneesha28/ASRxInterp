"""5.4 Error regimes (prior-completed vs evidence-limited) and pronunciation-label validation."""
from __future__ import annotations

import difflib
from pathlib import Path

import numpy as np
import pandas as pd

from ..align.normalize import normalize_word

DEVIANT_CODES = {"s", "d", "a"}


def add_prior_support(words: pd.DataFrame, ablations=("sil", "avg")) -> pd.DataFrame:
    w = words.copy()
    for a in ablations:
        if f"prior_lp_produced_{a}" in w:
            w[f"prior_support_{a}"] = w[f"prior_lp_produced_{a}"] - w[f"prior_lp_reference_{a}"]
    return w


def classify(w: pd.DataFrame, abl: str, audio_dep_cut: float, support_cut: float = 0.0) -> pd.Series:
    ps, ad = w[f"prior_support_{abl}"], w[f"audio_dep_{abl}"]
    lab = np.where((ps > support_cut) & (ad < audio_dep_cut), "prior-completed", "evidence-limited")
    return pd.Series(np.where(ps.isna(), None, lab), index=w.index)


def parse_l2arctic_textgrid(path: Path) -> list[tuple[str, bool]]:
    """Words of an L2-ARCTIC annotation TextGrid with a deviant flag: True if any phone in the
    word's interval is tagged as a substitution (s), deletion (d) or addition (a).
    Phone labels with errors look like 'CPL,PPL,s'."""
    from praatio import textgrid

    tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
    names = {n.lower(): n for n in tg.tierNames}
    wt = tg.getTier(names.get("words", tg.tierNames[0]))
    pt = tg.getTier(names.get("phones", tg.tierNames[-1]))
    phones = [(e.start, e.end, e.label) for e in pt.entries]
    out = []
    for e in wt.entries:
        lab = e.label.strip()
        if not lab or lab.lower() in {"sil", "sp", "spn", "<sil>"}:
            continue
        dev = False
        for s, en, pl in phones:
            if s >= e.start - 1e-6 and en <= e.end + 1e-6:
                parts = [x.strip().lower() for x in pl.split(",")]
                if len(parts) >= 3 and parts[2] in DEVIANT_CODES:
                    dev = True
                    break
        out.append((lab, dev))
    return out


def map_annotation_to_ref(ann: list[tuple[str, bool]], ref_norm: list[str]) -> dict[int, bool]:
    """Align annotation words to normalized reference words; return ref_idx -> deviant."""
    a_norm = [normalize_word(w) for w, _ in ann]
    sm = difflib.SequenceMatcher(a=a_norm, b=ref_norm, autojunk=False)
    out = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            out[blk.b + k] = ann[blk.a + k][1]
    return out
