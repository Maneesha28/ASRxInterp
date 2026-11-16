"""Hidden-state storage: per model and corpus, shards of <= 50,000 words.

Layout:
  outputs/acts/<model_tag>/<corpus>/shard_XXXX/
     fixed/L{k:02d}_{state}.npy  float16 [n_words, d]   (seven fixed depths [+ extra layers])
     fixed/index.parquet         utt_id, word_idx (row order = word-table row order)
     sweep/L{k:02d}_{state}.npy  all layers for the sweep subset
     sweep/index.parquet
     enc_mid.npy                 mean-pooled middle-encoder-layer state per utterance
     utt_index.parquet           utt_id per enc_mid row
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import AtomicDir, save_npy_f16


class ShardWriter:
    def __init__(self, fixed_layers: list[int], all_layers: list[int], states: list[str], max_words: int):
        self.fixed_layers, self.all_layers, self.states = fixed_layers, all_layers, states
        self.max_words = max_words
        self.fixed = defaultdict(list)
        self.sweep = defaultdict(list)
        self.fixed_idx: list[tuple[str, int]] = []
        self.sweep_idx: list[tuple[str, int]] = []
        self.enc_mid: list[np.ndarray] = []
        self.utt_ids: list[str] = []

    def add_utt(self, utt_id: str, enc_mid: np.ndarray | None) -> None:
        if enc_mid is not None:
            self.enc_mid.append(enc_mid.astype(np.float16))
            self.utt_ids.append(utt_id)

    def add_words(self, utt_id: str, states: dict[str, np.ndarray], in_sweep: bool) -> None:
        """states[state] has shape [n_layers_total, n_words, d] indexed by hidden-state index."""
        n = next(iter(states.values())).shape[1]
        if n == 0:
            return
        for st in self.states:
            for k in self.fixed_layers:
                self.fixed[(k, st)].append(states[st][k])
            if in_sweep:
                for k in self.all_layers:
                    self.sweep[(k, st)].append(states[st][k])
        self.fixed_idx += [(utt_id, i) for i in range(n)]
        if in_sweep:
            self.sweep_idx += [(utt_id, i) for i in range(n)]

    @property
    def n_words(self) -> int:
        return len(self.fixed_idx)

    def write(self, final_dir: Path) -> None:
        assert self.n_words <= self.max_words, (
            f"shard has {self.n_words} words > {self.max_words}; lower utts_per_shard")
        with AtomicDir(final_dir) as tmp:
            for tier, store, idx in (("fixed", self.fixed, self.fixed_idx), ("sweep", self.sweep, self.sweep_idx)):
                d = tmp / tier
                d.mkdir()
                pd.DataFrame(idx, columns=["utt_id", "word_idx"]).to_parquet(d / "index.parquet", index=False)
                for (k, st), chunks in store.items():
                    save_npy_f16(np.concatenate(chunks, 0), d / f"L{k:02d}_{st}.npy")
            if self.enc_mid:
                save_npy_f16(np.stack(self.enc_mid), tmp / "enc_mid.npy")
                pd.DataFrame({"utt_id": self.utt_ids}).to_parquet(tmp / "utt_index.parquet", index=False)


def corpus_dir(acts_root: Path, model_tag: str, corpus: str) -> Path:
    return acts_root / model_tag / corpus


def shard_dirs(acts_root: Path, model_tag: str, corpus: str) -> list[Path]:
    d = corpus_dir(acts_root, model_tag, corpus)
    return sorted(p for p in d.glob("shard_*") if p.is_dir() and not p.name.endswith(".tmp"))


def available_layers(acts_root: Path, model_tag: str, corpus: str, tier: str = "fixed") -> dict[str, list[int]]:
    sh = shard_dirs(acts_root, model_tag, corpus)
    if not sh:
        return {}
    out: dict[str, list[int]] = defaultdict(list)
    for f in sorted((sh[0] / tier).glob("L*_*.npy")):
        k, st = f.stem[1:].split("_", 1)
        out[st].append(int(k))
    return dict(out)


def load_layer(acts_root: Path, model_tag: str, corpus: str, layer: int, state: str,
               tier: str = "fixed") -> tuple[pd.DataFrame, np.ndarray]:
    """Concatenate one layer/state across shards. Returns (index df, float16 array)."""
    idx, arrs = [], []
    for sd in shard_dirs(acts_root, model_tag, corpus):
        f = sd / tier / f"L{layer:02d}_{state}.npy"
        ix = pd.read_parquet(sd / tier / "index.parquet")
        if len(ix) == 0:
            continue
        if not f.exists():
            raise FileNotFoundError(f"{f} missing (layer {layer} not stored in tier {tier})")
        idx.append(ix)
        arrs.append(np.load(f, mmap_mode="r"))
    if not idx:
        return pd.DataFrame(columns=["utt_id", "word_idx"]), np.zeros((0, 0), np.float16)
    return pd.concat(idx, ignore_index=True), np.concatenate(arrs, 0)


def load_enc_mid(acts_root: Path, model_tag: str, corpus: str) -> tuple[pd.DataFrame, np.ndarray]:
    idx, arrs = [], []
    for sd in shard_dirs(acts_root, model_tag, corpus):
        if (sd / "enc_mid.npy").exists():
            idx.append(pd.read_parquet(sd / "utt_index.parquet"))
            arrs.append(np.load(sd / "enc_mid.npy"))
    if not idx:
        return pd.DataFrame(columns=["utt_id"]), np.zeros((0, 0), np.float16)
    return pd.concat(idx, ignore_index=True), np.concatenate(arrs, 0)
