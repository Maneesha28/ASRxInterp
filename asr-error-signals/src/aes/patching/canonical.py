"""5.1 Canonical text and forced-prefix errors."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.audio import load_audio


def canonical_sequences(utts: pd.DataFrame) -> dict[str, list[int]]:
    """sentence_id -> most frequent fully-correct token sequence (sentences read by >= 2 speakers)."""
    out = {}
    n_spk = utts.groupby("sentence_id")["spk"].nunique()
    multi = set(n_spk[n_spk >= 2].index)
    ok = utts[(utts.hyp_norm == utts.ref_norm) & utts.sentence_id.isin(multi) & (utts.n_ref_words > 0)]
    for sid, g in ok.groupby("sentence_id"):
        cnt = Counter(tuple(int(x) for x in t) for t in g.tokens)
        best = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        out[sid] = list(best)
    return out


def canonical_words(runner, C: list[int]) -> list[dict]:
    """Kept words of C with their first-token index k, predicting position t = k-1, last token, and
    the reference word index (C's normalized words equal the normalized reference, in order)."""
    from ..align.normalize import normalize_word
    raws, spans, _ = runner.words_of(C)
    out, r = [], 0
    for w, (a, z) in zip(raws, spans):
        if normalize_word(w):
            out.append({"word_i": r, "word": normalize_word(w), "k": a, "t": a - 1, "k_end": z, "tok": C[a]})
            r += 1
    return out


@torch.no_grad()
def forced_prefix_table(runner, utts_by_sentence: dict[str, pd.DataFrame], canon: dict[str, list[int]],
                        right_min_prob: float, batch_size: int, log=print) -> pd.DataFrame:
    """Teacher-force C for every speaker of each sentence; label each word wrong/right."""
    rows = []
    n_sent = len(canon)
    for si, (sid, C) in enumerate(canon.items()):
        g = utts_by_sentence[sid]
        words = canonical_words(runner, C)
        if not words:
            continue
        recs = g.to_dict("records")
        for b0 in range(0, len(recs), batch_size):
            chunk = recs[b0: b0 + batch_size]
            audios = [load_audio(r["audio_path"], r.get("start_s"), r.get("end_s")) for r in chunk]
            enc, _ = runner.encode(runner.features(audios))
            logits, _ = runner.forced(enc, [C] * len(chunk), hidden=False)
            ml = runner.mask_logits(logits)
            ts = torch.tensor([w["t"] for w in words], device=ml.device)
            toks = torch.tensor([w["tok"] for w in words], device=ml.device)
            lp = F.log_softmax(ml[:, ts], -1)  # [B, n_words, V]
            am = lp.argmax(-1)
            pc = lp.gather(2, toks[None, :, None].expand(len(chunk), -1, 1)).squeeze(2).exp()
            raw = logits[:, ts].float()
            ld = raw.gather(2, toks[None, :, None].expand(len(chunk), -1, 1)).squeeze(2) - \
                raw.gather(2, am[:, :, None]).squeeze(2)
            for bi, r in enumerate(chunk):
                for wi, w in enumerate(words):
                    a = int(am[bi, wi])
                    p = float(pc[bi, wi])
                    rows.append({"utt_id": r["utt_id"], "spk": r["spk"], "sentence_id": sid, "split": r["split"],
                                 "group": r["group"], "word_i": w["word_i"], "word": w["word"], "k": w["k"],
                                 "t": w["t"], "k_end": w["k_end"], "c_tok": w["tok"], "argmax_tok": a,
                                 "p_correct": p, "ld_c_minus_argmax": float(ld[bi, wi]),
                                 "wrong": a != w["tok"], "right": (a == w["tok"]) and p >= right_min_prob})
        if si % 50 == 0:
            log(f"[5] forced-prefix: {si + 1}/{n_sent} sentences")
    return pd.DataFrame(rows)


def free_error_flags(fp: pd.DataFrame, words: pd.DataFrame) -> pd.Series:
    """For each forced-prefix row, was reference word `word_i` an error in free decoding?
    A reference word is correct in free decoding iff some hypothesis word is a hit on it."""
    hits = words[words.error_type == "hit"][["utt_id", "ref_idx"]].drop_duplicates()
    hits = set(zip(hits.utt_id, hits.ref_idx.astype(int)))
    return pd.Series([(u, int(i)) not in hits for u, i in zip(fp.utt_id, fp.word_i)], index=fp.index)
