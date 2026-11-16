"""wav2vec2 CTC: greedy decoding, word frame spans, frame-posterior confidences and
mean-pooled frame hidden states per word (one state, 'mean'; no ablations)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .common import build_utt_words, word_rows
from .whisper import BatchResult


class CTCRunner:
    family = "ctc"
    states = ("mean",)

    def __init__(self, checkpoint: str, device: torch.device, dtype: torch.dtype, decode_cfg: dict):
        self.ckpt = checkpoint
        self.device, self.dtype = device, dtype
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
        mc = self.model.config
        self.n_dec = mc.num_hidden_layers  # hidden_states has n+1 entries
        self.n_enc = mc.num_hidden_layers
        self.d = mc.hidden_size
        tok = self.processor.tokenizer
        self.blank = tok.pad_token_id
        self.delim = tok.convert_tokens_to_ids(tok.word_delimiter_token)
        self.id2ch = tok.convert_ids_to_tokens(list(range(mc.vocab_size)))
        self.n_prefix = 0

    @torch.no_grad()
    def process_batch(self, rows, audios, snrs, abl_refs, want_acts, sweep_flags, b2_flags) -> BatchResult:
        if self.model.config.feat_extract_norm != "layer" and len(rows) > 1:
            # Group-norm feature encoders normalise over time, so zero padding would change
            # the outputs. Run these models one utterance at a time.
            merged = BatchResult(stats=None)
            for i in range(len(rows)):
                r = self.process_batch(rows[i:i + 1], audios[i:i + 1], snrs[i:i + 1], abl_refs, want_acts,
                                       sweep_flags[i:i + 1], b2_flags[i:i + 1])
                merged.words += r.words
                merged.dels += r.dels
                merged.utts += r.utts
                merged.acts += r.acts
                merged.enc_mid += r.enc_mid
                if merged.stats is None:
                    merged.stats = r.stats
                else:
                    for k, v in r.stats.items():
                        if isinstance(v, (int, float)):
                            merged.stats[k] += v
                        elif isinstance(v, list):
                            merged.stats[k] += v
            return merged
        res = BatchResult(stats={"b1_match": 0, "b1_total": 0, "b2_absdiff": [], "lp_real": [], "lp_abl": {},
                                 "a3_ok": 0, "a3_total": 0, "dropped_words": 0, "no_eos": 0})
        durs = [len(a) / 16000 for a in audios]
        inp = self.processor(audios, sampling_rate=16000, return_tensors="pt", padding=True)
        iv = inp.input_values.to(self.device, self.dtype)
        am = inp.get("attention_mask")
        am = am.to(self.device) if am is not None and self.model.config.feat_extract_norm == "layer" else None
        out = self.model(iv, attention_mask=am, output_hidden_states=want_acts)
        lp = F.log_softmax(out.logits.float(), -1)  # [B, T, V]
        n_frames_valid = self.model._get_feat_extract_output_lengths(
            torch.tensor([len(a) for a in audios])).tolist()
        if want_acts:
            Hs = torch.stack(out.hidden_states, 0)  # [L+1, B, T, d]
        for b, row in enumerate(rows):
            Tb = int(n_frames_valid[b])
            lpb = lp[b, :Tb]
            best = lpb.argmax(-1).cpu().numpy()
            maxp = lpb.max(-1).values.exp().cpu().numpy()
            p = lpb.exp()
            ent = (-torch.where(p > 0, p * lpb, torch.zeros_like(p)).sum(-1)).cpu().numpy()
            top2 = lpb.topk(2, -1).values
            margin = (top2[:, 0] - top2[:, 1]).cpu().numpy()
            # greedy CTC: collapse repeats, drop blanks; track frames of each emitted char
            chars, frames = [], []
            prev = -1
            for t, c in enumerate(best):
                if c != prev and c != self.blank:
                    chars.append(int(c))
                    frames.append([t])
                elif c == prev and c != self.blank:
                    frames[-1].append(t)
                prev = c
            words, spans = [], []
            cur, cur_f = "", []
            for c, fr in zip(chars, frames):
                if c == self.delim:
                    if cur:
                        words.append(cur)
                        spans.append((cur_f[0], cur_f[-1]))
                    cur, cur_f = "", []
                else:
                    cur += self.id2ch[c]
                    cur_f += fr
            if cur:
                words.append(cur)
                spans.append((cur_f[0], cur_f[-1]))
            uw = build_utt_words(words, spans, row["ref_text"], row["corpus"], len(chars))
            res.stats["a3_total"] += 1
            res.stats["a3_ok"] += 1
            res.stats["dropped_words"] += uw.n_dropped
            feats = []
            for (a, z) in uw.spans:
                sl = slice(a, z + 1)
                emitted = [maxp[f] for c, fr in zip(chars, frames) if c != self.delim for f in fr[:1] if a <= f <= z]
                feats.append({
                    "conf_min": float(maxp[sl].min()), "conf_mean": float(maxp[sl].mean()),
                    "conf_prod": float(np.prod(emitted)) if emitted else float("nan"),
                    "conf_last": float(maxp[z]), "ent_mean": float(ent[sl].mean()),
                    "ent_max": float(ent[sl].max()), "margin_min": float(margin[sl].min()),
                })
            wrows, drows = word_rows(row, self.ckpt, uw, feats, durs[b], snrs[b])
            for r in wrows:
                r["n_tokens"] = sum(1 for c, fr in zip(chars, frames) if c != self.delim and r["tok_start"] <= fr[0] <= r["tok_end"])
            res.words += wrows
            res.dels += drows
            res.utts.append({
                "utt_id": row["utt_id"], "model": self.ckpt, "n_prefix": 0, "tokens": chars, "eos": True,
                "hyp_text": " ".join(words), "hyp_norm": " ".join(uw.word_norm), "ref_norm": " ".join(uw.ref_norm),
                "n_hyp_words": len(uw.word_norm), "n_ref_words": len(uw.ref_norm), "hits": uw.align.hits,
                "subs": uw.align.subs, "ins": uw.align.ins, "dels": uw.align.dels, "duration_s": durs[b],
                "snr_est": snrs[b],
            })
            if want_acts:
                vecs = np.stack([Hs[:, b, a:z + 1].float().mean(1).cpu().numpy() for a, z in uw.spans], 1) \
                    if uw.spans else np.zeros((Hs.shape[0], 0, self.d), np.float32)
                res.acts.append((row["utt_id"], {"mean": vecs.astype(np.float16)}, sweep_flags[b]))
                mid = Hs[self.n_enc // 2, b, :Tb].float().mean(0).cpu().numpy()
                res.enc_mid.append((row["utt_id"], mid))
        return res

    def silence_encoding(self):
        return None
