"""Atomic writes and simple shard bookkeeping (ground rule 10: resumable stages)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def stable_hash(*parts, mod: int | None = None) -> int:
    h = int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)
    return h % mod if mod else h


def hash_unit(*parts) -> float:
    """Deterministic pseudo-uniform number in [0, 1) from the given parts."""
    return stable_hash(*parts) / float(16 ** 15)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def write_table(df: pd.DataFrame, path_no_ext: Path) -> None:
    """Parquet and CSV side by side (reporting convention)."""
    path_no_ext = Path(path_no_ext)
    write_parquet(df, path_no_ext.with_suffix(".parquet"))
    tmp = path_no_ext.with_name(path_no_ext.name + ".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path_no_ext.with_suffix(".csv"))


def write_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


class AtomicDir:
    """Write into <dir>.tmp and rename to <dir> on success."""

    def __init__(self, final: Path):
        self.final = Path(final)
        self.tmp = self.final.with_name(self.final.name + ".tmp")

    def __enter__(self) -> Path:
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        return self.tmp

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            if self.final.exists():
                shutil.rmtree(self.final)
            self.tmp.replace(self.final)
        return False


def save_npy_f16(arr: np.ndarray, path: Path) -> None:
    np.save(path, np.ascontiguousarray(arr, dtype=np.float16))


def load_npy(path: Path, mmap: bool = True) -> np.ndarray:
    return np.load(path, mmap_mode="r" if mmap else None)
