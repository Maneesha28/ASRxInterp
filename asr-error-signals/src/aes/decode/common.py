"""Shared pieces of Stage 1: token->word grouping, word features, word-table rows."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from wordfreq import zipf_frequency

from ..align.align import align_words
from ..align.normalize import normalize_word, split_reference

SPACE_MARK = "Ġ"  # 'Ġ', byte-level BPE leading-space marker


def group_words(token_strs: list[str], positions: list[int]) -> list[tuple[int, int]]:
    """Group text tokens into words.

    A new word starts at the first text token and at any token whose text begins with a
    space. Returns inclusive (tok_start, tok_end) spans in full-sequence indices.
    `positions` must be consecutive indices in the decoder sequence.
    """
    spans: list[list[int]] = []
    for k, (s, pos) in enumerate(zip(token_strs, positions)):
        if k == 0 or s.startswith(SPACE_MARK) or s.startswith(" "):
            spans.append([pos, pos])
        else:
            spans[-1][1] = pos
    return [(a, b) for a, b in spans]


@dataclass
class UttWords:
    """Words of one hypothesis after normalization and alignment."""
    word_raw: list[str]
    word_norm: list[str]
    spans: list[tuple[int, int]]  # inclusive token (or frame) spans, kept words only
    n_dropped: int
    n_text_tokens: int
    all_spans: list[tuple[int, int]]  # spans before dropping empty-normalized words (A3)
    ref_norm: list[str]
    ref_raw: list[str]
    align: object = None
    extra: dict = field(default_factory=dict)


def build_utt_words(word_raw_all: list[str], spans_all: list[tuple[int, int]], ref_text: str,
                    corpus: str, n_text_tokens: int) -> UttWords:
    raw, norm, spans = [], [], []
    for w, sp in zip(word_raw_all, spans_all):
        n = normalize_word(w)
        if n:
            raw.append(w)
            norm.append(n)
            spans.append(sp)
    ref_norm, ref_raw = split_reference(ref_text, corpus)
    uw = UttWords(raw, norm, spans, len(word_raw_all) - len(raw), n_text_tokens, spans_all, ref_norm, ref_raw)
    uw.align = align_words(ref_norm, norm)
    return uw


def token_conf_features(lps: np.ndarray, ents: np.ndarray, margins: np.ndarray) -> dict[str, float]:
    p = np.exp(lps.astype(np.float64))
    return {
        "conf_min": float(p.min()), "conf_mean": float(p.mean()), "conf_prod": float(np.exp(lps.sum())),
        "conf_last": float(p[-1]), "ent_mean": float(ents.mean()), "ent_max": float(ents.max()),
        "margin_min": float(margins.min()),
    }


def slot_word_flags(slot_spans: str | None, n_ref: int) -> np.ndarray:
    """Sonos slot spans as 'a-b;c-d' (inclusive reference word indices) -> boolean per ref word."""
    flags = np.zeros(n_ref, dtype=bool)
    if not slot_spans:
        return flags
    for part in str(slot_spans).replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        part = part.split(":")[-1]  # allow 'artist:3-5'
        a, _, b = part.partition("-")
        a, b = int(a), int(b or a)
        flags[max(a, 0): min(b + 1, n_ref)] = True
    return flags


def word_rows(utt: dict, model: str, uw: UttWords, tokfeat: list[dict], duration: float,
              snr: float) -> tuple[list[dict], list[dict]]:
    """Word-table rows and deletion rows for one utterance."""
    n = len(uw.word_norm)
    al = uw.align
    is_slot = slot_word_flags(utt.get("slot_spans"), len(uw.ref_norm))
    rows = []
    for i in range(n):
        ref_i = al.ref_idx[i]
        rows.append({
            "utt_id": utt["utt_id"], "model": model, "word_idx": i,
            "word_raw": uw.word_raw[i], "word_norm": uw.word_norm[i],
            "tok_start": uw.spans[i][0], "tok_end": uw.spans[i][1],
            "n_tokens": uw.spans[i][1] - uw.spans[i][0] + 1,
            "label": al.label[i], "error_type": al.error_type[i],
            "ref_word": al.ref_word[i] if al.error_type[i] == "sub" else None,
            "ref_idx": ref_i if ref_i is not None else -1,
            **tokfeat[i],
            "word_freq": zipf_frequency(uw.word_norm[i], "en"),
            "word_len": len(uw.word_norm[i]),
            "position_frac": i / max(n - 1, 1),
            "is_name": bool(is_slot[ref_i]) if ref_i is not None and len(is_slot) else False,
            "utt_duration": duration, "utt_n_words": n,
            "speech_rate": n / duration if duration > 0 else math.nan,
            "snr_est": snr,
        })
    dels = [{"utt_id": utt["utt_id"], "model": model, "ref_idx": r, "ref_word": w, "prev_hyp_word_idx": h}
            for r, w, h in al.deletions]
    return rows, dels
