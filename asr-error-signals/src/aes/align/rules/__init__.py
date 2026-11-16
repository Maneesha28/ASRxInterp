"""Corpus-specific reference cleanup rules: one module per corpus.

Each module defines `clean(text: str) -> str`, applied to the reference text before
word splitting. Corpora without a module use the identity.
"""
from __future__ import annotations

import importlib


def clean_reference(text: str, corpus: str | None) -> str:
    if not corpus:
        return text
    try:
        mod = importlib.import_module(f"{__name__}.{corpus}")
    except ModuleNotFoundError:
        return text
    return mod.clean(text)
