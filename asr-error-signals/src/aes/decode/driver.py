"""Stage 1+2 orchestration shared by the decode, prepare and finalize scripts."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..acts.store import ShardWriter, corpus_dir
from ..config import Config, fixed_layers
from ..data.audio import load_audio, snr_estimate
from ..data.manifest import load_manifest
from ..io import AtomicDir, hash_unit, write_json
from .whisper import resolve_device, resolve_dtype


def make_runner(cfg: Config):
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    if cfg.family == "whisper":
        from .whisper import WhisperRunner
        return WhisperRunner(cfg.model, device, dtype, cfg.decode)
    if cfg.family == "ctc":
        from .ctc import CTCRunner
        return CTCRunner(cfg.model, device, dtype, cfg.decode)
    from .qwen import QwenRunner
    return QwenRunner(cfg.model, device, dtype, cfg.decode)


def corpus_utts(cfg: Config, corpus: str) -> pd.DataFrame:
    m = load_manifest(cfg.paths, corpus).sort_values("utt_id").reset_index(drop=True)
    if cfg.get("max_utts_per_corpus"):
        # smoke tests only: first N/speakers utterances of every speaker
        m = m.groupby("speaker_id", group_keys=False).head(
            max(1, int(cfg.max_utts_per_corpus) // max(m.speaker_id.nunique(), 1)))
        m = m.sort_values("utt_id").reset_index(drop=True)
    return m


def shard_plan(cfg: Config) -> list[tuple[str, int, pd.DataFrame]]:
    plan = []
    n = cfg.utts_per_shard
    for c in cfg.corpora:
        m = corpus_utts(cfg, c)
        for i, start in enumerate(range(0, len(m), n)):
            plan.append((c, i, m.iloc[start: start + n]))
    return plan


def words_shard_dir(cfg: Config, corpus: str, i: int) -> Path:
    return cfg.paths.words / cfg.model_tag / corpus / f"shard_{i:04d}"


def acts_shard_dir(cfg: Config, corpus: str, i: int) -> Path:
    return corpus_dir(cfg.paths.acts, cfg.model_tag, corpus) / f"shard_{i:04d}"


def shard_done(cfg: Config, corpus: str, i: int) -> bool:
    w = words_shard_dir(cfg, corpus, i).exists()
    a = acts_shard_dir(cfg, corpus, i).exists() or not cfg.acts["enabled"]
    return w and a


class _UttDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.rows = df.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = load_audio(r["audio_path"], r.get("start_s"), r.get("end_s"))
        return r, x, snr_estimate(x)


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]


def loader(cfg: Config, df: pd.DataFrame, batch_size: int | None = None) -> DataLoader:
    return DataLoader(_UttDataset(df), batch_size=batch_size or cfg.batch_size, shuffle=False,
                      num_workers=cfg.num_workers, collate_fn=_collate,
                      persistent_workers=False, prefetch_factor=4 if cfg.num_workers else None)


def ablation_ref_path(cfg: Config) -> Path:
    return cfg.paths.acts / cfg.model_tag / "ablation_refs.pt"


def load_ablation_refs(cfg: Config) -> dict[str, torch.Tensor] | None:
    if cfg.family != "whisper" or not cfg.ablation["enabled"]:
        return None
    p = ablation_ref_path(cfg)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run scripts/stage_1_prepare.py first")
    refs = torch.load(p)
    return {"sil": refs["sil"], "avg": refs["avg"]}


def run_shard(cfg: Config, runner, corpus: str, i: int, df: pd.DataFrame, abl_refs,
              write: bool = True, log_every: int = 10) -> dict:
    want_acts = bool(cfg.acts["enabled"])
    n_layers = runner.n_dec
    fl = fixed_layers(cfg, n_layers)
    all_layers = list(range(n_layers + 1))
    writer = ShardWriter(fl, all_layers, list(runner.states), cfg.acts["max_words_per_shard"])
    words, dels, utts = [], [], []
    agg = {"b1_match": 0, "b1_total": 0, "b2_absdiff": [], "lp_real": [], "lp_abl": {}, "a3_ok": 0,
           "a3_total": 0, "dropped_words": 0, "no_eos": 0}
    b2_left = cfg.checks["b2_n_utts"]
    t0 = time.time()
    n_done = 0
    for bi, (rows, audios, snrs) in enumerate(loader(cfg, df)):
        sweep = [r["split"] == "development" and hash_unit("sweep", cfg.seed, r["utt_id"]) < cfg.acts["sweep_fraction"]
                 for r in rows]
        b2 = []
        for _ in rows:
            b2.append(b2_left > 0)
            b2_left -= 1
        res = runner.process_batch(rows, audios, snrs, abl_refs, want_acts, sweep, b2)
        words += res.words
        dels += res.dels
        utts += res.utts
        for uid, st, sw in res.acts:
            writer.add_words(uid, st, sw)
        for uid, mid in res.enc_mid:
            writer.add_utt(uid, mid)
        for k, v in res.stats.items():
            if k == "lp_abl":
                for n_, vals in v.items():
                    agg["lp_abl"].setdefault(n_, []).extend(vals)
            elif isinstance(v, list):
                agg[k] += v
            else:
                agg[k] += v
        n_done += len(rows)
        if bi % log_every == 0:
            el = time.time() - t0
            print(f"[1] {corpus} shard {i}: {n_done}/{len(df)} utts, {el:.0f}s, {n_done / max(el, 1e-9):.2f} utt/s",
                  flush=True)
    elapsed = time.time() - t0
    wdf = pd.DataFrame(words)
    stats = {
        "corpus": corpus, "shard": i, "n_utts": len(df), "n_words": len(wdf), "elapsed_s": elapsed,
        "utt_per_s": len(df) / max(elapsed, 1e-9),
        "b1_match": agg["b1_match"], "b1_total": agg["b1_total"],
        "b2_n_tokens": len(agg["b2_absdiff"]),
        "b2_max_absdiff": float(np.max(agg["b2_absdiff"])) if agg["b2_absdiff"] else None,
        "b2_mean_absdiff": float(np.mean(agg["b2_absdiff"])) if agg["b2_absdiff"] else None,
        "b2_p99_absdiff": float(np.percentile(agg["b2_absdiff"], 99)) if agg["b2_absdiff"] else None,
        "a3_ok": agg["a3_ok"], "a3_total": agg["a3_total"], "dropped_words": agg["dropped_words"],
        "no_eos": agg["no_eos"],
        "lp_real_mean": float(np.mean(agg["lp_real"])) if agg["lp_real"] else None,
        "lp_abl_mean": {k: float(np.mean(v)) for k, v in agg["lp_abl"].items() if v},
        "acts_rows": writer.n_words if want_acts else None,
        "sweep_rows": len(writer.sweep_idx) if want_acts else None,
        "device": str(runner.device), "dtype": str(runner.dtype),
    }
    if write:
        if want_acts:
            assert writer.n_words == len(wdf), f"B3: acts rows {writer.n_words} != word rows {len(wdf)}"
            writer.write(acts_shard_dir(cfg, corpus, i))
        with AtomicDir(words_shard_dir(cfg, corpus, i)) as tmp:
            wdf.to_parquet(tmp / "words.parquet", index=False)
            pd.DataFrame(dels, columns=["utt_id", "model", "ref_idx", "ref_word", "prev_hyp_word_idx"]) \
                .to_parquet(tmp / "deletions.parquet", index=False)
            pd.DataFrame(utts).to_parquet(tmp / "utts.parquet", index=False)
            write_json(stats, tmp / "stats.json")
    return stats


def load_stage1(cfg: Config, corpora: list[str] | None = None, model_tag: str | None = None):
    """Concatenate word, deletion and utterance tables across shards."""
    mt = model_tag or cfg.model_tag
    W, D, U, S = [], [], [], []
    for c in corpora or cfg.corpora:
        root = cfg.paths.words / mt / c
        for sd in sorted(p for p in root.glob("shard_*") if p.is_dir() and not p.name.endswith(".tmp")):
            w = pd.read_parquet(sd / "words.parquet")
            w["corpus"] = c
            w["shard"] = int(sd.name.split("_")[1])
            W.append(w)
            d = pd.read_parquet(sd / "deletions.parquet")
            d["corpus"] = c
            D.append(d)
            u = pd.read_parquet(sd / "utts.parquet")
            u["corpus"] = c
            u["shard"] = int(sd.name.split("_")[1])
            U.append(u)
            from ..io import read_json
            S.append(read_json(sd / "stats.json"))
    if not W:
        raise FileNotFoundError(f"No Stage 1 shards for {mt} in {corpora or cfg.corpora}")
    return (pd.concat(W, ignore_index=True), pd.concat(D, ignore_index=True), pd.concat(U, ignore_index=True), S)
