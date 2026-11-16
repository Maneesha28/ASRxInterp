"""Word normalization, applied identically to hypothesis and reference words.

Unicode NFKC, lowercase, strip punctuation except word-internal apostrophes.
Corpus-specific markup removal lives in aes.align.rules.<corpus> and is applied to
the *reference text* before it is split into words.
"""
from __future__ import annotations

import hashlib
import unicodedata

_APOSTROPHES = {"’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'"}


def normalize_word(word: str) -> str:
    w = unicodedata.normalize("NFKC", word).lower()
    for a, b in _APOSTROPHES.items():
        w = w.replace(a, b)
    w = "".join(ch for ch in w if ch.isalnum() or ch == "'")
    return w.strip("'")


def strip_edge_punct(word: str) -> str:
    """Raw form of a reference word without surrounding punctuation, case kept."""
    i, j = 0, len(word)
    while i < j and not word[i].isalnum():
        i += 1
    while j > i and not word[j - 1].isalnum():
        j -= 1
    return word[i:j]


def split_reference(text: str, corpus: str | None = None) -> tuple[list[str], list[str]]:
    """Return (normalized words, raw words with edge punctuation removed), empties dropped."""
    from .rules import clean_reference

    text = clean_reference(text, corpus)
    norm, raw = [], []
    for tok in text.split():
        n = normalize_word(tok)
        if n:
            norm.append(n)
            raw.append(strip_edge_punct(unicodedata.normalize("NFKC", tok)))
    return norm, raw


def normalized_text(text: str, corpus: str | None = None) -> str:
    return " ".join(split_reference(text, corpus)[0])


def sentence_id(text: str, corpus: str | None = None) -> str:
    return hashlib.sha1(normalized_text(text, corpus).encode()).hexdigest()[:16]
