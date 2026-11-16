"""5.3 Speaker-contrast patching: one batch per pair.

Batch layout (all rows teacher-forced on the canonical sequence C, except the placebo
source row which uses its own sentence's canonical sequence C'):
  row 0  B unpatched            (gives LD_B)
  row 1  A unpatched            (gives LD_A)
  row 2  P unpatched            (placebo source: speaker A on a different sentence)
  rows 3+ patched rows (B base unless 'reverse', which uses A as base)

Two forward passes of the same shape: an unpatched caching pass and the patched pass. Using
the same batch shape keeps numerics identical for unpatched rows, which E1/E2 rely on.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from ..data.audio import load_audio
from ..io import stable_hash
from .hooks import PatchSpec, caching, n_hooks, patched


class PairPatcher:
    def __init__(self, runner, probe: dict | None, fp32: bool = False):
        self.runner = runner
        self.model = runner.model if not fp32 else copy.deepcopy(runner.model).float()
        self.dtype = next(self.model.parameters()).dtype
        self.L = runner.n_dec
        mc = self.model.config
        self.n_heads = mc.decoder_attention_heads
        self.dh = mc.d_model // self.n_heads
        self.probe = probe
        self._enc_cache: dict[str, torch.Tensor] = {}
        self.dev = runner.device

    # ------------------------------------------------------------ helpers
    def encode(self, rec: dict) -> torch.Tensor:
        k = rec["utt_id"]
        if k not in self._enc_cache:
            if len(self._enc_cache) > 256:
                self._enc_cache.clear()
            x = load_audio(rec["audio_path"], rec.get("start_s"), rec.get("end_s"))
            f = self.runner.features([x]).to(self.dtype)
            with torch.no_grad():
                self._enc_cache[k] = self.model.model.encoder(f).last_hidden_state[0]
        return self._enc_cache[k]

    def _mask(self, lg: torch.Tensor, t: int) -> torch.Tensor:
        lg = lg.float().clone()
        r = self.runner
        if r.suppress.numel():
            lg[:, r.suppress] = -math.inf
        if t == r.n_prefix - 1 and r.begin_suppress.numel():
            lg[:, r.begin_suppress] = -math.inf
        return lg

    @torch.no_grad()
    def _forward(self, enc: torch.Tensor, ids: torch.Tensor, t: int, probe_pos: int | None):
        out = self.model.model.decoder(input_ids=ids, encoder_hidden_states=enc, use_cache=False,
                                       output_hidden_states=self.probe is not None)
        h = out.last_hidden_state[:, t]
        logits = self.model.proj_out(h).float()
        ps = None
        if self.probe is not None and probe_pos is not None:
            hp = out.hidden_states[self.probe["layer"]][:, probe_pos].float().cpu().numpy().astype(np.float64)
            ps = ((hp - self.probe["mean"]) / self.probe["std"]) @ self.probe["w"] + self.probe["b"]
        return logits, ps

    def single_logits(self, enc_b: torch.Tensor, C: list[int], t: int) -> torch.Tensor:
        ids = torch.tensor([C], device=self.dev)
        lg, _ = self._forward(enc_b[None], ids, t, None)
        return lg[0]

    # ------------------------------------------------------------ main
    def build_rows(self, mode: str, head_layers: list[int] | None):
        L = self.L
        rows = [("base_B", None, None, "B"), ("base_A", None, None, "A"), ("base_P", None, None, "P")]
        if mode == "main":
            for comp in ("self", "cross", "ffn"):
                for l in range(L):
                    rows.append(("single", comp, (l,), "B"))
            for l in range(L):
                rows.append(("cum_lo", "cross", tuple(range(0, l + 1)), "B"))
                rows.append(("cum_hi", "cross", tuple(range(l, L)), "B"))
            rows.append(("pos_ceiling", "cross", tuple(range(L)), "B"))
            rows.append(("full_ceiling", "cross", tuple(range(L)), "B"))
            rows.append(("self_patch", "cross", tuple(range(L)), "B"))
            for l in range(L):
                rows.append(("placebo_single", "cross", (l,), "B"))
                rows.append(("placebo_cum_lo", "cross", tuple(range(0, l + 1)), "B"))
                rows.append(("placebo_cum_hi", "cross", tuple(range(l, L)), "B"))
                rows.append(("random_single", "cross", (l,), "B"))
                rows.append(("reverse_single", "cross", (l,), "A"))
            rows.append(("placebo_pos_ceiling", "cross", tuple(range(L)), "B"))
            rows.append(("reverse_full", "cross", tuple(range(L)), "A"))
        elif mode == "heads":
            for l in head_layers:
                for h in range(self.n_heads):
                    rows.append((f"head_{h}", "heads", (l,), "B"))
        return rows

    @torch.no_grad()
    def process(self, pair: dict, recA: dict, recB: dict, recP: dict | None, C: list[int], Cp: list[int] | None,
                mode: str = "main", head_layers: list[int] | None = None, seed: int = 0) -> tuple[list[dict], dict]:
        t, c, b = int(pair["t"]), int(pair["c_tok"]), int(pair["b_tok"])
        probe_pos = None
        if self.probe is not None:
            probe_pos = t if self.probe["state"] == "pre" else int(pair["k_end"])
        encA, encB = self.encode(recA), self.encode(recB)
        encP = self.encode(recP) if recP is not None else encB
        T = len(C)
        Cp_ = (Cp[:T] + [self.runner.eos] * max(0, T - len(Cp))) if Cp is not None else C
        rows = self.build_rows(mode, head_layers)
        if recP is None:
            rows = [r for r in rows if not r[0].startswith("placebo")]
        n = len(rows)
        base_enc = {"A": encA, "B": encB, "P": encP}
        enc = torch.stack([base_enc[r[3]] if r[0] != "base_P" else encP for r in rows])
        ids = torch.tensor([Cp_ if r[0] == "base_P" else C for r in rows], device=self.dev)

        # E4 reference: B alone, before any hooks
        assert n_hooks(self.model) == 0, "E4: hooks present before pair"
        lgB_alone = self.single_logits(encB, C, t)

        # pass 1: unpatched, cache rows 0 (B), 1 (A), 2 (P)
        with caching(self.model, [0, 1, 2], self.L, heads=(mode == "heads")) as cache:
            lg0, ps0 = self._forward(enc, ids, t, probe_pos)

        spec = PatchSpec()
        positions_all = list(range(0, t + 1))
        gen = torch.Generator(device="cpu").manual_seed(stable_hash("rand", seed, pair.get("pair_id", 0), mod=2**31))
        for ri, (kind, comp, layers, base) in enumerate(rows):
            if kind.startswith("base"):
                continue
            if kind.startswith("head_"):
                h = int(kind.split("_")[1])
                l = layers[0]
                vec = cache[("heads_in", l)][1][t, h * self.dh:(h + 1) * self.dh]
                spec.add_head(ri, l, t, h, vec)
                continue
            src_row = {"single": 1, "cum_lo": 1, "cum_hi": 1, "pos_ceiling": 1, "full_ceiling": 1, "self_patch": 0,
                       "reverse_single": 0, "reverse_full": 0}.get(kind, 2 if kind.startswith("placebo") else 1)
            pos = positions_all if kind in ("full_ceiling", "self_patch", "reverse_full") else [t]
            for l in layers:
                if kind == "random_single":
                    vA = cache[(comp, l)][1][t].float()
                    vB = cache[(comp, l)][0][t].float()
                    u = torch.randn(vB.shape, generator=gen).to(vB.device)
                    u = u / u.norm()
                    vec = (vB + u * (vA - vB).norm())[None]
                else:
                    vec = cache[(comp, l)][src_row][pos]
                spec.add(ri, comp, l, pos, vec)

        with patched(self.model, spec, self.dh):
            lg, ps = self._forward(enc, ids, t, probe_pos)
        assert n_hooks(self.model) == 0, "E4: hooks leaked after pair"
        lgB_after = self.single_logits(encB, C, t)

        # metrics
        ml = self._mask(lg, t)
        ml0 = self._mask(lg0, t)
        LD = (lg[:, c] - lg[:, b]).cpu().numpy()
        LD_B, LD_A = float(LD[0]), float(LD[1])
        gap = LD_A - LD_B
        p = F.softmax(ml, -1)
        ent = (-(p * torch.where(p > 0, p.log(), torch.zeros_like(p))).sum(-1)).cpu().numpy()
        flip = (ml.argmax(-1) == c).cpu().numpy()
        out = []
        for ri, (kind, comp, layers, base) in enumerate(rows):
            if kind == "base_P":
                continue
            base_row = 1 if base == "A" else 0
            rec = {"pair_id": pair.get("pair_id"), "row_kind": kind, "comp": comp,
                   "layer": layers[0] if layers and len(layers) == 1 else -1,
                   "layer_lo": min(layers) if layers else -1, "layer_hi": max(layers) if layers else -1,
                   "base": base, "LD": float(LD[ri]), "LD_A": LD_A, "LD_B": LD_B, "gap": gap,
                   "flip_to_c": bool(flip[ri]), "d_entropy": float(ent[ri] - ent[base_row])}
            if base == "B":
                rec["restoration"] = (float(LD[ri]) - LD_B) / gap if gap != 0 else float("nan")
            else:
                rec["destroyed"] = (LD_A - float(LD[ri])) / gap if gap != 0 else float("nan")
            if ps is not None:
                rec["d_probe"] = float(ps[ri] - ps[base_row])
            out.append(rec)
        checks = {
            "pair_id": pair.get("pair_id"), "gap": gap,
            "e4_maxdiff": float((lgB_after - lgB_alone).abs().max()),
            "unpatched_consistency": float((lg0[0] - lg[0]).abs().max()),
            "ld_b_alone": float(lgB_alone[c] - lgB_alone[b]),
            "dtype": str(self.dtype),
        }
        return out, checks
