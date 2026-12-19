#!/usr/bin/env python
"""Stage 11 (exploratory, Whisper, GPU): does strengthening the decoder's use of the audio shrink
the accent penalty?

Each decoder layer reads the audio through cross-attention. This stage multiplies the output of
cross-attention by a factor alpha in chosen layers, during decoding and scoring alike, and
decodes again:
  alpha > 1   the decoder weighs the audio more, relative to the text it has written so far
  alpha < 1   the decoder weighs the audio less (a dose-response check: if the penalty comes from
              the decoder under-using accented audio, it should grow here)
Layer scopes:
  late        the layers where Stage 5's patching restored most of the speaker difference
              (single-layer cross-attention restoration at least 25% of the peak)
  all         every decoder layer

Decoded: the annotated L2-ARCTIC utterances and the native utterances of the same sentences
(the recording-matched copy from Stage 9 when the config uses it). Each condition writes its own
word tables (words/<model>__xattn_<scope>_<alpha>), so nothing mixes with the plain model's.
Condition "base" (alpha = 1) is decoded the same way and must reproduce Stage 8.

Outcomes per condition (Stage 8 definitions, C - N at matched positions):
  P1 accent penalty; error rates of N, C and D; and the CHANGE from base, with a paired two-level
  bootstrap (the same utterances are decoded in every condition).
A useful intervention lowers P1 without raising the native error rate.

Usage: python scripts/stage_11_intervene.py --config configs/control/l2chan_whisper_large_v3.yaml
       [--conditions base late:1.2 all:1.2 ...]
"""
from __future__ import annotations

import argparse
import copy
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_8_accent_penalty as s8  # noqa: E402

from aes.config import Config, load_config  # noqa: E402
from aes.data.manifest import load_manifests  # noqa: E402
from aes.decode.driver import corpus_utts, make_runner, run_shard, words_shard_dir  # noqa: E402
from aes.io import write_json, write_table  # noqa: E402
from aes.runlog import Report, seed_everything  # noqa: E402

DEFAULT_CONDITIONS = ["base", "late:0.8", "late:1.2", "late:1.5", "all:0.8", "all:1.2", "all:1.5"]
REPRO_TOL = 0.003


# ------------------------------------------------------------------ conditions and hooks
def parse_condition(c: str) -> tuple[str, float]:
    if c == "base":
        return "base", 1.0
    scope, a = c.split(":")
    if scope not in ("late", "all"):
        raise ValueError(f"unknown scope {scope!r} in {c!r}")
    return scope, float(a)


def cond_tag(cfg: Config, scope: str, alpha: float) -> str:
    return f"{cfg.model_tag}__xattn_base" if scope == "base" else f"{cfg.model_tag}__xattn_{scope}_{alpha:g}"


def late_layers(cfg: Config, n_dec: int, base_run: str, rep: Report) -> list[int]:
    """Layers whose single-layer cross-attention restoration (Stage 5, development, all pairs) is at least
    25% of the peak. Falls back to the last 30% of layers if the Stage 5 table is missing."""
    f = cfg.paths.reports / "stage_5" / base_run / "restoration_map.csv"
    if f.exists():
        R = pd.read_csv(f)
        d = R[(R.split == "development") & (R.row_kind == "single") & (R.comp == "cross") & (R.pair_type == "all")]
        if len(d):
            d = d.groupby("layer").mean_restoration.mean()
            peak = d.max()
            ls = sorted(int(x) for x in d.index[d >= 0.25 * peak])
            rep.add("Late layers", f"From `{f}`: peak single-layer restoration {peak:.3f} at layer {int(d.idxmax())}; "
                                   f"layers at >= 25% of the peak: {ls}.")
            return ls
    ls = list(range(int(round(0.7 * n_dec)), n_dec))
    rep.deviation(f"Stage 5 restoration map for {base_run} not found; 'late' = layers {ls} (last 30%).")
    return ls


@contextmanager
def scaled_cross_attention(model, layers: list[int], alpha: float):
    """Multiply the output of cross-attention (after its output projection) by alpha in `layers`."""
    hs = []
    if alpha != 1.0:
        for l in layers:
            mod = model.model.decoder.layers[l].encoder_attn.out_proj
            hs.append(mod.register_forward_hook(lambda m, i, o, a=alpha: o * a))
    try:
        yield
    finally:
        for h in hs:
            h.remove()
    assert all(not model.model.decoder.layers[l].encoder_attn.out_proj._forward_hooks for l in layers)


# ------------------------------------------------------------------ data
def utterance_subset(cfg: Config) -> dict[str, pd.DataFrame]:
    """Annotated L2-ARCTIC utterances, and native utterances of the same sentences."""
    man = load_manifests(cfg.paths, cfg.corpora)
    ann = man[(man.corpus == "l2arctic") & man.has_phone_annotation.fillna(False).astype(bool)]
    sids = set(ann.sentence_id)
    out = {}
    for c in cfg.corpora:
        u = corpus_utts(cfg, c)
        u = u[u.utt_id.isin(ann.utt_id)] if c == "l2arctic" else u[u.native.astype(bool) & u.sentence_id.isin(sids)]
        out[c] = u.reset_index(drop=True)
    return out


def decode_condition(cfg_c: Config, runner, subset: dict[str, pd.DataFrame], layers: list[int], alpha: float):
    n = int(cfg_c.utts_per_shard)
    with scaled_cross_attention(runner.model, layers, alpha):
        for corpus, df in subset.items():
            for i, a in enumerate(range(0, len(df), n)):
                if words_shard_dir(cfg_c, corpus, i).exists():
                    print(f"[11] {cfg_c.words_tag} {corpus} shard {i}: done, skipping", flush=True)
                    continue
                st = run_shard(cfg_c, runner, corpus, i, df.iloc[a:a + n], None)
                print(f"[11] {cfg_c.words_tag} {corpus} shard {i}: {st['n_words']} words, "
                      f"{st['utt_per_s']:.2f} utt/s, B1 {st['b1_match']}/{st['b1_total']}", flush=True)


def condition_cfg(cfg: Config, tag: str) -> Config:
    c = Config(copy.deepcopy(dict(cfg)))
    c["words_tag"] = tag
    c["acts"] = {**c["acts"], "enabled": False}
    c["ablation"] = {**c["ablation"], "enabled": False}
    return c


# ------------------------------------------------------------------ outcomes
def outcomes(base: pd.DataFrame, cond: pd.DataFrame, nb: int, seed: int, is_base: bool) -> dict:
    """P1 and class error rates in one condition, and the paired change from base."""
    r = {}
    pt, lo, hi, p = s8.boot(cond[cond.cls.isin(["C", "N"])], lambda d: s8.matched_diff(d, "err"), nb, seed)
    r.update(P1=pt, P1_lo=lo, P1_hi=hi)
    for k in ("N", "C", "D"):
        r[f"err_{k}"] = float(cond.loc[cond.cls == k, "err"].mean())
    if is_base:
        return r
    j = base[["utt_id", "ref_idx", "err", "cls", "spk", "key_code"]].merge(
        cond[["utt_id", "ref_idx", "err"]].rename(columns={"err": "err_c"}), on=["utt_id", "ref_idx"], how="inner")
    j["d_err"] = j.err_c - j.err
    pt, lo, hi, p = s8.boot(j[j.cls.isin(["C", "N"])], lambda d: s8.matched_diff(d, "d_err"), nb, seed)
    r.update(dP1=pt, dP1_lo=lo, dP1_hi=hi, dP1_p=p, n_paired=len(j))
    for k in ("N", "C"):
        jk = j[j.cls == k]
        pt, lo, hi, p = s8.boot(jk, lambda d: float(d.d_err.mean()), nb, seed)
        r.update({f"d_err_{k}": pt, f"d_err_{k}_lo": lo, f"d_err_{k}_hi": hi})
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--analyze-only", action="store_true", help="skip decoding (all conditions already decoded)")
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    nb = args.n_boot or cfg.probes["n_boot"]
    iv = cfg.get("intervention") or {}
    conds = [parse_condition(c) for c in (args.conditions or iv.get("conditions") or DEFAULT_CONDITIONS)]
    if ("base", 1.0) not in conds:
        conds = [("base", 1.0)] + conds
    rep = Report("11", cfg, title="Strengthening the decoder's use of the audio: does the accent penalty shrink?")
    rep.add("Status", "**Exploratory.** See the script's docstring for the design.")
    if cfg.family != "whisper":
        rep.add("Skipped", "Whisper only (the intervention scales decoder cross-attention).")
        return rep.finish()
    base_run = (cfg.get("control") or {}).get("base_run") or cfg.run_name
    subset = utterance_subset(cfg)
    rep.add("Utterances", ", ".join(f"{c}: {len(d)}" for c, d in subset.items()))

    runner = None if args.analyze_only else make_runner(cfg)
    n_dec = runner.n_dec if runner else int(iv.get("n_decoder_layers", 0))
    if not n_dec:
        from transformers import AutoConfig
        n_dec = AutoConfig.from_pretrained(cfg.model).decoder_layers
    late = [int(x) for x in iv["late_layers"]] if "late_layers" in iv else late_layers(cfg, n_dec, base_run, rep)
    scope_layers = {"base": [], "late": late, "all": list(range(n_dec))}

    results, tables = [], {}
    for scope, alpha in conds:
        tag = cond_tag(cfg, scope, alpha)
        cfg_c = condition_cfg(cfg, tag)
        if runner is not None:
            decode_condition(cfg_c, runner, subset, scope_layers[scope], alpha)
        sub_rep = Report("11", cfg_c, title="")      # collects the annotation check; not written
        ref, _ = s8.classified_words(cfg_c, sub_rep, "all")
        m, _, _ = s8.matched_positions(ref)
        tables[(scope, alpha)] = m
        print(f"[11] {tag}: {len(m)} words at matched positions", flush=True)
    base = tables[("base", 1.0)]
    for (scope, alpha), m in tables.items():
        if scope != "base":
            m = m.merge(base[["utt_id", "ref_idx", "key_code"]].rename(columns={"key_code": "_k"}),
                        on=["utt_id", "ref_idx"], how="inner")
            m["key_code"] = m.pop("_k")
        r = outcomes(base, m, nb, cfg.seed, scope == "base")
        results.append({"condition": "base" if scope == "base" else f"{scope}:{alpha:g}", "scope": scope,
                        "alpha": alpha, "layers": str(scope_layers[scope]) if scope != "all" else "all", **r})
        print(f"[11] {scope}:{alpha:g} P1={r['P1']:.4f}", flush=True)
    T = pd.DataFrame(results)
    write_table(T, rep.dir / "conditions")

    # reproduction check: base must match this config's Stage 8 P1
    f8 = cfg.paths.reports / "stage_8" / cfg.run_name / "decisive_tests.csv"
    b = T[T.scope == "base"].iloc[0]
    if f8.exists():
        A = pd.read_csv(f8)
        a = A[(A.id == "P1") & (A.contrast == "C - N")].estimate.iloc[0]
        rep.check(f"base condition reproduces Stage 8 P1 within {REPRO_TOL}", abs(b.P1 - a) <= REPRO_TOL,
                  f"Stage 8 {a:.4f}, base {b.P1:.4f}")
    else:
        rep.check("Stage 8 P1 available for the reproduction check", False, f"missing {f8}", blocking=False)

    show = ["condition", "P1", "P1_lo", "P1_hi", "dP1", "dP1_lo", "dP1_hi", "err_N", "d_err_N", "d_err_N_lo",
            "d_err_N_hi", "err_C", "d_err_C", "err_D"]
    rep.add_table("Accent penalty (P1) and error rates under each condition", T[[c for c in show if c in T]].round(4),
                  note="P1 = error rate of correctly pronounced non-native words minus native words at the same "
                       "positions. dP1 = change in P1 from base (paired: same utterances). d_err_N, d_err_C = change "
                       "in the native and canonical non-native error rates. Intervals: two-level bootstrap.")
    # verdict: best penalty reduction that does not hurt natives
    cand = T[(T.scope != "base") & (T.alpha > 1)].copy()
    rows = []
    for r in cand.itertuples():
        helps = r.dP1_hi < 0
        safe = r.d_err_N_hi <= 0.002          # native error rate not raised by more than 0.2 points
        rows.append((r.condition, helps, safe, r.dP1, r.P1, r.d_err_N))
    good = [x for x in rows if x[1] and x[2]]
    dose = T[(T.scope != "base") & (T.alpha < 1)]
    lines = []
    if good:
        best = min(good, key=lambda x: x[3])
        lines.append(f"Strengthening cross-attention reduces the accent penalty without hurting native speech: best "
                     f"is {best[0]}, P1 {b.P1:.4f} -> {best[4]:.4f} (change {best[3]:+.4f}), native error change "
                     f"{best[5]:+.4f}.")
    elif any(x[1] for x in rows):
        lines.append("Strengthening cross-attention reduces the penalty only by also raising native errors; it is not "
                     "a clean fix.")
    else:
        lines.append("Strengthening cross-attention does not reduce the accent penalty. The penalty is not caused by "
                     "the decoder under-weighting the audio it receives; look upstream, at the encoder.")
    for r in dose.itertuples():
        lines.append(f"Dose check {r.condition}: P1 change {r.dP1:+.4f} [{r.dP1_lo:+.4f}, {r.dP1_hi:+.4f}] "
                     f"(the decoder-side account predicts an increase).")
    rep.add("Verdict", "\n\n".join(lines))
    write_json({"verdict": lines, "conditions": T.to_dict("records"), "late_layers": late}, rep.dir / "summary.json")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
