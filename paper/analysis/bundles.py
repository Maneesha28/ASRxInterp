"""Find report files across all result bundles.

Each CHPC run produces a bundle `aes_results_<time>.tar.gz` in asr-error-signals/results/. A bundle
holds the reports of every run that existed on scratch at that time, so the same report can appear
in several bundles. For every report we use the copy from the newest bundle that contains it.

Bundles are unpacked once into analysis/.cache/ (ignored by git).
"""
from __future__ import annotations

import re
import tarfile
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "asr-error-signals" / "results"
CACHE = HERE / ".cache"


def bundles() -> list[Path]:
    """Unpacked bundle folders, oldest first."""
    CACHE.mkdir(exist_ok=True)
    out = []
    for tgz in sorted(RESULTS.glob("aes_results_*.tar*")):
        name = re.sub(r"\.tar(\.gz)?$", "", tgz.name)
        dest = CACHE / name
        if not dest.exists():
            with tarfile.open(tgz) as t:
                members = [m for m in t.getmembers() if "/reports/" in m.name or m.name.endswith("/reports")]
                t.extractall(CACHE, members=members, filter="data")
        if dest.exists():
            out.append(dest)
    return out


@lru_cache(maxsize=None)
def _index() -> dict[str, Path]:
    """Report path relative to reports/ -> file in the newest bundle that has it."""
    idx: dict[str, Path] = {}
    for b in bundles():                       # oldest first, so newer bundles overwrite
        rep = b / "reports"
        for f in rep.rglob("*"):
            if f.is_file():
                idx[str(f.relative_to(rep))] = f
    return idx


def find(rel: str) -> Path | None:
    return _index().get(rel)


def table(rel: str) -> pd.DataFrame | None:
    """Read reports/<rel> (a .csv) from the newest bundle, or None if no bundle has it yet."""
    f = find(rel)
    return pd.read_csv(f) if f is not None else None


def source_of(rel: str) -> str:
    f = find(rel)
    return f.relative_to(CACHE).parts[0] if f is not None else "missing"
