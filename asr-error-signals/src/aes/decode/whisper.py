"""Whisper: Stage 1 (greedy decode, words, confidences) and Stage 2 (teacher-forced
hidden states and audio ablations) in one GPU pass per batch."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

from .common import build_utt_words, group_words, token_conf_features, word_rows

ENC_FRAMES_PER_S = 50  # 1500 encoder frames per 30 s window


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "float16" and device.type == "cuda":
        return torch.float16
    if name == "bfloat16" and device.type == "cuda":
        return torch.bfloat16
    return torch.float32


@dataclass
class BatchResult:
    words: list[dict] = field(default_factory=list)
    dels: list[dict] = field(default_factory=list)
    utts: list[dict] = field(default_factory=list)
    acts: list[tuple[str, dict, bool]] = field(default_factory=list)  # (utt_id, {state: [L+1,n,d]}, in_sweep)
    enc_mid: list[tuple[str, np.ndarray]] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class WhisperRunner:
    family = "whisper"
    states = ("pre", "post")

    def __init__(self, checkpoint: str, device: torch.device, dtype: torch.dtype, decode_cfg: dict):
        self.ckpt = checkpoint
        self.device, self.dtype = device, dtype
        self.processor = WhisperProcessor.from_pretrained(checkpoint)
        self.model = WhisperForConditionalGeneration.from_pretrained(checkpoint, dtype=dtype).to(device).eval()
        self.tok = self.processor.tokenizer
        mc = self.model.config
        self.n_dec, self.n_enc, self.d = mc.decoder_layers, mc.encoder_layers, mc.d_model
        self.decode_cfg = decode_cfg
        gc = self.model.generation_config
        self.eos = gc.eos_token_id
        c2i = self.tok.convert_tokens_to_ids
        lang = decode_cfg.get("language", "en")
        self.prefix = [gc.decoder_start_token_id, c2i(f"<|{lang}|>"), c2i(f"<|{decode_cfg.get('task', 'transcribe')}|>"),
                       c2i("<|notimestamps|>")]
        assert all(isinstance(x, int) and x >= 0 for x in self.prefix), self.prefix
        self.n_prefix = len(self.prefix)
        self.suppress = torch.tensor(list(gc.suppress_tokens or []), dtype=torch.long, device=device)
        self.begin_suppress = torch.tensor(list(gc.begin_suppress_tokens or []), dtype=torch.long, device=device)
        self.timestamp_begin = gc.no_timestamps_token_id + 1
        self.special = set(self.tok.all_special_ids)
        self.id2tok = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))

    # ------------------------------------------------------------------ basics
    def is_text(self, tid: int) -> bool:
        return tid not in self.special and tid < self.timestamp_begin

    def features(self, audios: list[np.ndarray]) -> torch.Tensor:
        f = self.processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features
        return f.to(self.device, self.dtype)

    @torch.no_grad()
    def encode(self, feats: torch.Tensor, durations: list[float] | None = None):
        out = self.model.model.encoder(feats, output_hidden_states=durations is not None)
        mid = None
        if durations is not None:
            h = out.hidden_states[self.n_enc // 2].float()
            mid = []
            for b, dur in enumerate(durations):
                n = max(1, min(h.shape[1], int(math.ceil(dur * ENC_FRAMES_PER_S))))
                mid.append(h[b, :n].mean(0).cpu().numpy())
        return out.last_hidden_state, mid

    def mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply generation's suppression to forced-pass logits (float32 copy)."""
        lg = logits.float().clone()
        if self.suppress.numel():
            lg[..., self.suppress] = -math.inf
        if self.begin_suppress.numel():
            lg[:, self.n_prefix - 1, self.begin_suppress] = -math.inf
        return lg

    @torch.no_grad()
    def generate(self, enc: torch.Tensor):
        dc = self.decode_cfg
        g = self.model.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc), language=dc.get("language", "en"),
            task=dc.get("task", "transcribe"), num_beams=dc.get("num_beams", 1), do_sample=dc.get("do_sample", False),
            return_timestamps=False, max_new_tokens=dc.get("max_new_tokens", 128),
            output_scores=True, return_dict_in_generate=True)
        n_steps = len(g.scores)
        seqs = g.sequences
        assert seqs.shape[1] >= n_steps, "generate returned fewer tokens than score steps"
        gen = seqs[:, seqs.shape[1] - n_steps:]
        B = gen.shape[0]
        lps = torch.zeros(B, n_steps)
        ents = torch.zeros(B, n_steps)
        margins = torch.zeros(B, n_steps)
        for k, sc in enumerate(g.scores):
            lp = F.log_softmax(sc.float(), -1)
            tk = gen[:, k]
            # greedy consistency: the chosen token is the arg-max of the processed scores
            am = lp.argmax(-1)
            not_done = torch.ones_like(tk, dtype=torch.bool) if k == 0 else (gen[:, :k] != self.eos).all(1)
            assert bool((am[not_done] == tk[not_done]).all()), "chosen token is not the arg-max of scores"
            p = lp.exp()
            ent = -torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1)
            top2 = lp.topk(2, -1).values
            lps[:, k] = lp.gather(1, tk[:, None]).squeeze(1).cpu()
            ents[:, k] = ent.cpu()
            margins[:, k] = (top2[:, 0] - top2[:, 1]).cpu()
        out = []
        for b in range(B):
            toks = gen[b].tolist()
            end = toks.index(self.eos) + 1 if self.eos in toks else len(toks)
            seq = self.prefix + toks[:end]
            out.append({"S": seq, "eos": self.eos in toks, "lp": lps[b, :end].numpy(),
                        "ent": ents[b, :end].numpy(), "margin": margins[b, :end].numpy()})
        return out

    @torch.no_grad()
    def forced(self, enc: torch.Tensor, seqs: list[list[int]], hidden: bool = True):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.eos, dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = torch.tensor(s)
        ids = ids.to(self.device)
        out = self.model(encoder_outputs=(enc,), decoder_input_ids=ids, output_hidden_states=hidden, use_cache=False)
        return out.logits, (out.decoder_hidden_states if hidden else None)

    # ------------------------------------------------------------------ words
    def words_of(self, S: list[int]) -> tuple[list[str], list[tuple[int, int]], int]:
        """Raw word strings and inclusive token spans in the full sequence S."""
        runs, cur = [], []
        for p in range(self.n_prefix, len(S)):
            if self.is_text(S[p]):
                cur.append(p)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        spans = []
        for run in runs:
            spans += group_words([self.id2tok[S[p]] for p in run], run)
        raws = [self.tok.decode([S[p] for p in range(a, b + 1)]).strip() for a, b in spans]
        return raws, spans, sum(len(r) for r in runs)

    def ref_first_token(self, ref_raw: str, produced_first_tok: int, produced_raw: str) -> int:
        form = ref_raw
        if produced_raw[:1].isupper() and form[:1].islower():
            form = form[:1].upper() + form[1:]
        lead = " " if self.id2tok[produced_first_tok].startswith("Ġ") else ""
        ids = self.tok.encode(lead + form, add_special_tokens=False)
        return ids[0] if ids else -1

    # ------------------------------------------------------------------ main batch
    @torch.no_grad()
    def process_batch(self, rows: list[dict], audios: list[np.ndarray], snrs: list[float],
                      abl_refs: dict[str, torch.Tensor] | None, want_acts: bool, sweep_flags: list[bool],
                      b2_flags: list[bool]) -> BatchResult:
        res = BatchResult(stats={"b1_match": 0, "b1_total": 0, "b2_absdiff": [], "lp_real": [],
                                 "lp_abl": {k: [] for k in (abl_refs or {})}, "a3_ok": 0, "a3_total": 0,
                                 "dropped_words": 0, "no_eos": 0})
        durs = [len(a) / 16000 for a in audios]
        feats = self.features(audios)
        enc, mid = self.encode(feats, durs if want_acts else None)
        gens = self.generate(enc)
        seqs = [g["S"] for g in gens]
        logits, H = self.forced(enc, seqs, hidden=want_acts)
        mlog = self.mask_logits(logits)
        if want_acts:
            Hs = torch.stack(H, 0)  # [L+1, B, T, d]

        utt_words = []
        for b, (row, g) in enumerate(zip(rows, gens)):
            S = g["S"]
            raws, spans, n_text = self.words_of(S)
            uw = build_utt_words(raws, spans, row["ref_text"], row["corpus"], n_text)
            utt_words.append(uw)
            # A3 coverage on the raw segmentation
            text_pos = [p for p in range(self.n_prefix, len(S)) if self.is_text(S[p])]
            covered = sorted(p for a, z in uw.all_spans for p in range(a, z + 1))
            res.stats["a3_total"] += 1
            res.stats["a3_ok"] += int(covered == text_pos)
            res.stats["dropped_words"] += uw.n_dropped
            res.stats["no_eos"] += int(not g["eos"])
            # B1: forced arg-max reproduces the hypothesis at every predicted position
            t_idx = torch.arange(self.n_prefix - 1, len(S) - 1, device=mlog.device)
            tgt = torch.tensor(S[self.n_prefix:], device=mlog.device)
            am = mlog[b, t_idx].argmax(-1)
            res.stats["b1_match"] += int((am == tgt).sum())
            res.stats["b1_total"] += len(tgt)
            if b2_flags[b]:
                flp = F.log_softmax(mlog[b, t_idx], -1).gather(1, tgt[:, None]).squeeze(1).cpu().numpy()
                res.stats["b2_absdiff"] += np.abs(flp - g["lp"]).tolist()

        # ---- per-word token features from generation scores
        gather_bt, gather_tok, gather_ref = [], [], []
        per_utt_feats = []
        for b, (g, uw) in enumerate(zip(gens, utt_words)):
            feats_b = []
            for i, (a, z) in enumerate(uw.spans):
                ks = np.arange(a, z + 1) - self.n_prefix  # generated-token indices
                feats_b.append(token_conf_features(g["lp"][ks], g["ent"][ks], g["margin"][ks]))
                gather_bt.append((b, a - 1))
                gather_tok.append(g["S"][a])
                rtok = -1
                if uw.align.error_type[i] == "sub":
                    r = uw.align.ref_idx[i]
                    rtok = self.ref_first_token(uw.ref_raw[r], g["S"][a], uw.word_raw[i])
                gather_ref.append(rtok)
            per_utt_feats.append(feats_b)

        # ---- real-audio and ablated distributions at the `pre` position
        abl_cols: dict[str, np.ndarray] = {}
        if gather_bt:
            bi = torch.tensor([x[0] for x in gather_bt], device=mlog.device)
            ti = torch.tensor([x[1] for x in gather_bt], device=mlog.device)
            tok = torch.tensor(gather_tok, device=mlog.device)
            rtok = torch.tensor(gather_ref, device=mlog.device)
            has_ref = rtok >= 0
            rtok_c = rtok.clamp(min=0)
            lp_real = F.log_softmax(mlog[bi, ti], -1)
            abl_cols["real_lp_produced"] = lp_real.gather(1, tok[:, None]).squeeze(1).cpu().numpy()
            rr = lp_real.gather(1, rtok_c[:, None]).squeeze(1)
            abl_cols["real_lp_reference"] = torch.where(has_ref, rr, torch.full_like(rr, math.nan)).cpu().numpy()
            res.stats["lp_real"] = abl_cols["real_lp_produced"].tolist()
            for name, ref_enc in (abl_refs or {}).items():
                e = ref_enc.to(self.device, self.dtype).expand(len(seqs), -1, -1)
                alog, _ = self.forced(e, seqs, hidden=False)
                alog = self.mask_logits(alog)
                lp_abl = F.log_softmax(alog[bi, ti], -1)
                pa = lp_abl.gather(1, tok[:, None]).squeeze(1)
                pr = lp_abl.gather(1, rtok_c[:, None]).squeeze(1)
                p_real = lp_real.exp()
                kl = torch.where(p_real > 0, p_real * (lp_real - lp_abl), torch.zeros_like(p_real)).sum(-1)
                abl_cols[f"prior_lp_produced_{name}"] = pa.cpu().numpy()
                abl_cols[f"prior_lp_reference_{name}"] = torch.where(
                    has_ref, pr, torch.full_like(pr, math.nan)).cpu().numpy()
                abl_cols[f"audio_dep_{name}"] = kl.cpu().numpy()
                res.stats["lp_abl"][name] = abl_cols[f"prior_lp_produced_{name}"].tolist()
                del alog, lp_abl

        # ---- rows, acts
        w_ptr = 0
        for b, (row, g, uw) in enumerate(zip(rows, gens, utt_words)):
            wrows, drows = word_rows(row, self.ckpt, uw, per_utt_feats[b], durs[b], snrs[b])
            for r in wrows:
                for k, v in abl_cols.items():
                    r[k] = float(v[w_ptr])
                w_ptr += 1
            res.words += wrows
            res.dels += drows
            res.utts.append({
                "utt_id": row["utt_id"], "model": self.ckpt, "n_prefix": self.n_prefix,
                "tokens": [int(x) for x in g["S"]], "eos": bool(g["eos"]),
                "hyp_text": self.tok.decode([t for t in g["S"] if self.is_text(t)]).strip(),
                "hyp_norm": " ".join(uw.word_norm), "ref_norm": " ".join(uw.ref_norm),
                "n_hyp_words": len(uw.word_norm), "n_ref_words": len(uw.ref_norm),
                "hits": uw.align.hits, "subs": uw.align.subs, "ins": uw.align.ins, "dels": uw.align.dels,
                "duration_s": durs[b], "snr_est": snrs[b],
            })
            if want_acts:
                pre = torch.tensor([a - 1 for a, _ in uw.spans], dtype=torch.long, device=Hs.device)
                post = torch.tensor([z for _, z in uw.spans], dtype=torch.long, device=Hs.device)
                st = {"pre": Hs[:, b, pre].cpu().numpy().astype(np.float16) if len(pre) else
                      np.zeros((Hs.shape[0], 0, self.d), np.float16),
                      "post": Hs[:, b, post].cpu().numpy().astype(np.float16) if len(post) else
                      np.zeros((Hs.shape[0], 0, self.d), np.float16)}
                res.acts.append((row["utt_id"], st, sweep_flags[b]))
                res.enc_mid.append((row["utt_id"], mid[b]))
        return res

    # ------------------------------------------------------------------ ablation refs
    @torch.no_grad()
    def silence_encoding(self) -> torch.Tensor:
        enc, _ = self.encode(self.features([np.zeros(16000 * 30, dtype=np.float32)]))
        return enc.float().cpu()
