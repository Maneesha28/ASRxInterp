#!/usr/bin/env python
"""Prepare the Speech Accent Archive (downloaded by scripts/saa_download.py) for the pipeline.

Each recording is one reading of the whole paragraph, often longer than Whisper's 30 s window.

  align   (GPU) Forced-align every reading to the paragraph with the CTC aligner (wav2vec2, as in
          Stage 12) and cut it into its four sentences, midway between the last word of one sentence
          and the first word of the next. Writes $AES_RAW/saa/aes_manifest_input.csv (one row per
          sentence; read by Stage 0's generic builder) and outputs/saa/alignment.parquet.
          A reading is dropped if alignment fails, if wav2vec2's own transcript is too far from the
          paragraph (word error rate > --max-wer: off-script or unusable audio), or if a sentence is
          shorter than 0.5 s or longer than 29.5 s.
  labels  (CPU) Line each IPA transcription up with the paragraph and label every non-native word
          canonical or deviant by comparing it with native readings (aes.data.saa). Writes
          outputs/word_labels/saa.parquet (utt_id, ref_idx, deviant, narrow_excess, ...), which Stage 8
          uses in place of L2-ARCTIC's TextGrids.

Natives: speakers whose archive name starts with "english" (the archive names files by native
language). The speaker sheet adds birthplace and age of English onset when it can be read.

  python scripts/saa_prepare.py --config configs/saa/saa_whisper_large_v3.yaml --step align
  python scripts/saa_prepare.py --config configs/saa/saa_whisper_large_v3.yaml --step labels
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from aes.align.align import align_words
from aes.config import load_config
from aes.data import saa
from aes.data.audio import SR, load_audio
from aes.io import hash_unit, write_json, write_table
from aes.runlog import Report, seed_everything

MIN_SENT_S, MAX_SENT_S = 0.5, 29.5


def raw_dir(cfg) -> Path:
    return cfg.paths.raw / "saa"


def out_dir(cfg) -> Path:
    return cfg.paths.outputs / "saa"


def speakers(cfg) -> pd.DataFrame:
    """Archive names with audio and a phonetic transcription, plus native English speakers with audio only
    (transcribed = False: no word labels; used as extra natives in a robustness check only)."""
    r = raw_dir(cfg)
    txt = {p.stem for p in (r / "txt").glob("*.txt")}
    aud = {p.stem: p for p in (r / "flac").glob("*.flac")}
    names = sorted((txt & set(aud)) | {n for n in aud if re.fullmatch(r"english\d+", n)})
    df = pd.DataFrame({"name": names, "audio_path": [str(aud[n]) for n in names]})
    df["first_language"] = [re.sub(r"\d+$", "", n) for n in names]
    df["native"] = df.first_language.eq("english")
    df["transcribed"] = df.name.isin(txt)
    return df.merge(speaker_sheet(cfg), on="name", how="left")


def speaker_sheet(cfg) -> pd.DataFrame:
    """Birthplace and English onset from speaker_information.xlsx, if it can be read (needs openpyxl)."""
    f = raw_dir(cfg) / "speaker_information.xlsx"
    empty = pd.DataFrame(columns=["name", "birthplace", "english_onset"])
    if not f.exists():
        return empty
    try:
        x = pd.read_excel(f)
    except Exception as e:  # noqa: BLE001
        print(f"[saa] speaker sheet not read ({e}); continuing without birthplace", flush=True)
        return empty
    cols = {c.lower(): c for c in x.columns}
    key = next((cols[c] for c in cols if c in ("speech_sample", "filename", "file", "name")), None)
    if key is None:   # find the column whose values look like archive names (letters + digits, maybe .mp3)
        key = next((c for c in x.columns
                    if x[c].astype(str).str.fullmatch(r"[a-z]+\d+(\.\w+)?").mean() > 0.5), None)
    if key is None:
        print(f"[saa] speaker sheet: no file-name column among {list(x.columns)}", flush=True)
        return empty
    bp = next((cols[c] for c in cols if "birth" in c and "place" in c), None) or \
        next((cols[c] for c in cols if "country" in c), None)
    on = next((cols[c] for c in cols if "onset" in c or ("age" in c and "english" in c)), None)
    out = pd.DataFrame({"name": x[key].astype(str).str.strip().str.replace(r"\.\w+$", "", regex=True)})
    out["birthplace"] = x[bp].astype(str) if bp else None
    out["english_onset"] = pd.to_numeric(x[on], errors="coerce") if on else np.nan
    print(f"[saa] speaker sheet: key {key!r}, birthplace {bp!r}, onset {on!r}", flush=True)
    return out.drop_duplicates("name")


def step_align(cfg, rep, args):
    from aes.align.forced import CTCAligner, word_times
    sp = speakers(cfg)
    tr = sp[sp.transcribed]
    rep.add("Speakers", f"{len(tr)} readings with a phonetic transcription and audio: {int(tr.native.sum())} native "
                        f"English, {int((~tr.native).sum())} non-native from "
                        f"{tr.loc[~tr.native, 'first_language'].nunique()} first languages. Plus "
                        f"{int((~sp.transcribed).sum())} native English readings without a transcription "
                        "(robustness check only).")
    para = saa.paragraph_words()
    words = [w for _, _, w in para]
    sent_of = np.array([k for k, _, _ in para])
    al = CTCAligner(args.aligner)
    id2c = {v: k for k, v in al.char2id.items()}
    rows, A, drop = [], [], {"too long": 0, "align failed": 0, "off script": 0, "bad sentence": 0}
    for j, r in enumerate(sp.itertuples()):
        x = load_audio(r.audio_path)
        dur = len(x) / SR
        if dur > args.max_s:
            drop["too long"] += 1
            continue
        lp = al.logp(x)
        # wav2vec2's own transcript (greedy), to catch off-script or unusable readings
        ids = lp.argmax(1)
        chars = [id2c.get(int(i), "") for k, i in enumerate(ids) if i != al.blank and (k == 0 or i != ids[k - 1])]
        hyp = [w.lower() for w in "".join(chars).replace("|", " ").split()]
        a = align_words(words, hyp)
        wer = (a.subs + a.dels + a.ins) / len(words)
        t = word_times(lp, words, al.char2id, al.blank, dur)
        if t is None:
            drop["align failed"] += 1
            continue
        if wer > args.max_wer:
            drop["off script"] += 1
            continue
        st, en, _, _ = t
        cuts = []
        for k in range(4):
            idx = np.where(sent_of == k)[0]
            a0 = max(0.0, st[idx[0]] - 0.3) if k == 0 else (en[idx[0] - 1] + st[idx[0]]) / 2
            a1 = min(dur, en[idx[-1]] + 0.3) if k == 3 else (en[idx[-1]] + st[idx[-1] + 1]) / 2
            cuts.append((a0, a1))
        if any(not (MIN_SENT_S <= b - a <= MAX_SENT_S) for a, b in cuts):
            drop["bad sentence"] += 1
            continue
        split = "development" if hash_unit("saa-split", cfg.seed, r.name) < 0.5 else "confirmation"
        for k, (a0, a1) in enumerate(cuts):
            rows.append({"utt_id": f"{r.name}/s{k}", "speaker_id": r.name, "audio_path": r.audio_path,
                         "start_s": round(a0, 3), "end_s": round(a1, 3), "duration_s": round(a1 - a0, 3),
                         "ref_text": saa.SENTENCES[k], "split": split, "native": bool(r.native),
                         "first_language": r.first_language.capitalize(),
                         "dialect_region": getattr(r, "birthplace", None),
                         "has_phone_annotation": bool(r.transcribed)})
        A.append({"name": r.name, "duration_s": dur, "w2v_wer": wer, "native": r.native,
                  "transcribed": bool(r.transcribed),
                  "english_onset": getattr(r, "english_onset", np.nan)})
        if j % 100 == 0:
            print(f"[saa] align {j}/{len(sp)}", flush=True)
    M = pd.DataFrame(rows)
    M.to_csv(raw_dir(cfg) / "aes_manifest_input.csv", index=False)
    write_table(pd.DataFrame(A), out_dir(cfg) / "alignment")
    kept = M.speaker_id.nunique() if len(M) else 0
    rep.add("Dropped readings", ", ".join(f"{k}: {v}" for k, v in drop.items()))
    rep.check("most readings kept", kept >= 0.8 * len(sp), f"{kept} of {len(sp)} readings kept "
              f"({int(M.drop_duplicates('speaker_id').native.sum()) if kept else 0} native)")
    rep.add("Output", f"`{raw_dir(cfg) / 'aes_manifest_input.csv'}`: {len(M)} sentences. Build the manifest with "
                      "scripts/stage_0_manifests.py (corpus saa).")


def step_labels(cfg, rep, args):
    sp = speakers(cfg)
    sp = sp[sp.transcribed]
    r = raw_dir(cfg)
    T = {n: (r / "txt" / f"{n}.txt").read_text(encoding="utf-8", errors="replace") for n in sp.name}
    W = saa.word_table(T, set(sp.loc[sp.native, "name"]), max_cost=args.max_cost)
    W = saa.label_words(W, min_native=args.min_native)
    W["utt_id"] = "saa/" + W.speaker + "/s" + W.sent.astype(str)
    out = cfg.paths.outputs / "word_labels"
    write_table(W, out / "saa")
    nn = W[~W.native]
    q = W.groupby("native").kind.value_counts(normalize=True).unstack(fill_value=0).round(3)
    rep.add_table("How transcribed words lined up with the paragraph (share of words)", q.reset_index(),
                  note="match: one token for one word; split: two tokens joined; merged: one token for two words "
                       "(both left unlabeled); unread: no token; far: a token too unlike the word to trust "
                       f"(distance > {args.max_cost}). Only match and split words get a label.")
    rep.check("most words line up", (W.kind.isin(["match", "split"])).mean() >= 0.85,
              f"{(W.kind.isin(['match', 'split'])).mean():.1%} of words matched or split")
    lab = nn.deviant.notna()
    rep.add("Labels", f"{int(lab.sum())} non-native words labeled: {int((nn.deviant == 0).sum())} canonical, "
                      f"{int((nn.deviant == 1).sum())} deviant ({nn.deviant.mean():.1%} deviant). A word is canonical "
                      f"if its phonemes match a form that at least {args.min_native} native speakers used.")
    sl = nn.groupby(nn.speaker.str.replace(r"\d+$", "", regex=True)).deviant.agg(["mean", "size"])
    sl = sl[sl["size"] >= 300].sort_values("mean")
    if len(sl):
        rep.add_table("Deviant share by first language (languages with at least 300 labeled words)",
                      sl.reset_index().rename(columns={"speaker": "first_language", "mean": "deviant_share",
                                                       "size": "words"}).round(3))
    write_json({"n_words": len(W), "n_labeled_nonnative": int(lab.sum()), "deviant_share": float(nn.deviant.mean())},
               out / "saa_summary.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["align", "labels"])
    ap.add_argument("--aligner", default="facebook/wav2vec2-large-960h")
    ap.add_argument("--max-wer", type=float, default=0.8)
    ap.add_argument("--max-s", type=float, default=150.0)
    ap.add_argument("--max-cost", type=float, default=0.6)
    ap.add_argument("--min-native", type=int, default=2)
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report(f"saa_{args.step}", cfg, title={"align": "Speech Accent Archive: sentence cutting",
                                                  "labels": "Speech Accent Archive: word labels"}[args.step])
    {"align": step_align, "labels": step_labels}[args.step](cfg, rep, args)
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
