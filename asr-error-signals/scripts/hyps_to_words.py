#!/usr/bin/env python
"""Turn plain transcripts from an external recognizer (scripts/decode_vibevoice.py) into the Stage 1
word tables (words / deletions / utts), so Stages 8 and 12 can run on that model unchanged.
Token-level confidences do not exist for these models, so the confidence columns are empty.

  python scripts/hyps_to_words.py --config configs/vibevoice/vibevoice_arctic.yaml
"""
from __future__ import annotations

import argparse
import math
import sys
from multiprocessing import Pool

import pandas as pd

from aes.config import load_config
from aes.data.audio import load_audio, snr_estimate
from aes.data.manifest import load_manifest
from aes.decode.common import build_utt_words, word_rows
from aes.decode.driver import words_shard_dir
from aes.io import AtomicDir, write_json
from aes.runlog import Report

NOCONF = {k: math.nan for k in ("conf_min", "conf_mean", "conf_prod", "conf_last", "ent_mean", "ent_max", "margin_min")}


def _snr(a):
    p, s, e = a
    try:
        return snr_estimate(load_audio(p, s, e))
    except Exception:  # noqa: BLE001
        return math.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rep = Report("hyps_to_words", cfg, title=f"Word tables from {cfg.model} transcripts")
    for corpus in cfg.corpora:
        hd = cfg.paths.outputs / "hyps" / cfg.model_tag / corpus
        files = sorted(hd.glob("chunk_*.parquet"))
        if not files:
            rep.check(f"transcripts for {corpus}", False, f"none under {hd}")
            continue
        H = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("utt_id").set_index("utt_id").hyp_text
        m = load_manifest(cfg.paths, corpus)
        m = m[m.utt_id.isin(H.index)].reset_index(drop=True)
        with Pool(max(1, int(cfg.num_workers))) as p:
            snrs = p.map(_snr, list(zip(m.audio_path, m.start_s, m.end_s)), chunksize=32)
        words, dels, utts = [], [], []
        for r, snr in zip(m.to_dict("records"), snrs):
            hyp = str(H.get(r["utt_id"]) or "")
            toks = hyp.split()
            uw = build_utt_words(toks, [(i, i) for i in range(len(toks))], r["ref_text"], corpus, len(toks))
            dur = float(r["duration_s"]) if r["duration_s"] == r["duration_s"] else math.nan
            w, d = word_rows(r, cfg.model, uw, [NOCONF] * len(uw.word_norm), dur, snr)
            words += w
            dels += d
            utts.append({"utt_id": r["utt_id"], "model": cfg.model, "n_prefix": 0, "eos": True, "hyp_text": hyp,
                         "hyp_norm": " ".join(uw.word_norm), "ref_norm": " ".join(uw.ref_norm),
                         "n_hyp_words": len(uw.word_norm), "n_ref_words": len(uw.ref_norm), "hits": uw.align.hits,
                         "subs": uw.align.subs, "ins": uw.align.ins, "dels": uw.align.dels, "duration_s": dur,
                         "snr_est": snr})
        U = pd.DataFrame(utts)
        with AtomicDir(words_shard_dir(cfg, corpus, 0)) as tmp:
            pd.DataFrame(words).to_parquet(tmp / "words.parquet", index=False)
            pd.DataFrame(dels, columns=["utt_id", "model", "ref_idx", "ref_word", "prev_hyp_word_idx"]) \
                .to_parquet(tmp / "deletions.parquet", index=False)
            U.to_parquet(tmp / "utts.parquet", index=False)
            write_json({"corpus": corpus, "shard": 0, "n_utts": len(U), "n_words": len(words)}, tmp / "stats.json")
        wer = (U.subs.sum() + U.dels.sum() + U.ins.sum()) / max(U.n_ref_words.sum(), 1)
        empty = float((U.n_hyp_words == 0).mean())
        rep.check(f"transcripts for {corpus}", len(U) > 0 and empty < 0.05,
                  f"{len(U)} utterances, WER {wer:.4f}, empty transcripts {empty:.2%}")
        by = U.merge(m[["utt_id", "native"]], on="utt_id").groupby("native").apply(
            lambda g: (g.subs.sum() + g.dels.sum() + g.ins.sum()) / max(g.n_ref_words.sum(), 1))
        rep.add(f"WER by group ({corpus})", ", ".join(f"{'native' if k else 'non-native'} {v:.4f}" for k, v in by.items()))
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
