#!/usr/bin/env python
"""Stage 10 (exploratory, Whisper): at which decoder layer does the accent penalty appear?

Stage 8 found that correctly pronounced non-native words (class C) are wrong more often than
native readings of the same words (class N). This stage reads the decoder's hidden states, which
Stage 1 already saved for every word, through the logit lens. The logit lens applies the model's
own output layer to an intermediate layer, which shows how strongly that layer already predicts
the right word. For every layer it compares C with N:

  lp_ref   log-probability of the reference word's first token
  top1_ref the reference word's first token is the top prediction

Only words whose earlier words were all recognized correctly are used ("prefix-clean"), so the
text the decoder has seen is identical for C and N. Any difference must come from the audio.
The comparison is made at matched positions (same sentence, same word), like Stage 8.

How to read it:
  - The gap is already about as large as at the output in the first layers where the word becomes
    readable: accented audio gives the decoder weaker evidence from the start (the encoder output
    or the first cross-attention reads), and later layers do not add the penalty.
  - The gap is small at first and grows in the last layers: the penalty arises late in the decoder,
    where the audio evidence is weighed against the language prior.
This is descriptive. Stage 11 tests the decoder side causally.

Usage: python scripts/stage_10_where.py --config configs/pilot_whisper_large_v3.yaml
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_8_accent_penalty as s8  # noqa: E402

from aes.align.normalize import split_reference  # noqa: E402
from aes.config import load_config  # noqa: E402
from aes.data.manifest import load_manifests  # noqa: E402
from aes.decode.driver import load_stage1  # noqa: E402
from aes.io import hash_unit, write_json, write_table  # noqa: E402
from aes.probes.data import attach_hidden, stored_layers  # noqa: E402
from aes.runlog import Report, seed_everything  # noqa: E402


def lens_words(cfg, rep, max_words: int, seed: int):
    """Prefix-clean hits and substitutions of classes N, C, D at matched positions, with the token
    ids needed for the lens."""
    ref, _ = s8.classified_words(cfg, rep, "all")
    if ref is None:
        return None
    m, _, _ = s8.matched_positions(ref)
    m = m[m.status.isin(["hit", "sub"]) & m.prefix_clean.astype(bool) & m.word_idx.notna()].copy()
    m["word_idx"] = m.word_idx.astype(int)
    words, _, utts, _ = load_stage1(cfg)
    m = m.merge(words[["utt_id", "word_idx", "tok_start", "word_raw"]], on=["utt_id", "word_idx"], how="inner")
    if len(m) > max_words:
        h = np.array([hash_unit("lens10", seed, u, w) for u, w in zip(m.utt_id, m.word_idx)])
        m = m.iloc[np.sort(np.argsort(h)[:max_words])]
    m["key_code"] = pd.factorize(m.key)[0]
    return m.reset_index(drop=True), utts


def token_ids(cfg, runner, W: pd.DataFrame, utts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tok_of = dict(zip(utts.utt_id, utts.tokens))
    man = load_manifests(cfg.paths, cfg.corpora).set_index("utt_id")
    raw: dict[str, list[str]] = {}
    ref_tok, first = [], []
    for r in W.itertuples():
        S = tok_of[r.utt_id]
        pt = int(S[int(r.tok_start)])
        first.append(int(r.tok_start) == runner.n_prefix)
        if r.status == "hit":
            ref_tok.append(pt)
            continue
        if r.utt_id not in raw:
            raw[r.utt_id] = split_reference(man.loc[r.utt_id, "ref_text"], man.loc[r.utt_id, "corpus"])[1]
        rr = raw[r.utt_id]
        ref_tok.append(runner.ref_first_token(rr[int(r.ref_idx)], pt, r.word_raw) if int(r.ref_idx) < len(rr) else -1)
    return np.array(ref_tok), np.array(first)


def lens(cfg, runner, W: pd.DataFrame, ref_tok: np.ndarray, first: np.ndarray, layers: list[int]):
    import torch
    import torch.nn.functional as F
    n_dec = runner.n_dec
    dec, proj, dev = runner.model.model.decoder, runner.model.proj_out, runner.device
    n, L = len(W), len(layers)
    lp = np.full((n, L), np.nan, np.float32)
    top = np.zeros((n, L), bool)
    key = W[["utt_id", "word_idx", "corpus"]]
    rt_all = np.clip(ref_tok, 0, None)
    for li, layer in enumerate(layers):
        sub, H = attach_hidden(cfg, key, layer, "pre", "fixed")
        assert len(sub) == n and (sub.utt_id.values == W.utt_id.values).all() \
            and (sub.word_idx.values == W.word_idx.values).all(), "lens row mismatch"
        for a in range(0, n, 2048):
            h = torch.from_numpy(np.asarray(H[a:a + 2048])).to(dev, runner.dtype)
            with torch.no_grad():
                if layer < n_dec:
                    h = dec.layer_norm(h)
                lg = proj(h).float()
                if runner.suppress.numel():
                    lg[:, runner.suppress] = -math.inf
                fm = torch.from_numpy(first[a:a + 2048]).to(dev)
                if runner.begin_suppress.numel() and fm.any():
                    rows_ = torch.nonzero(fm).squeeze(1)
                    lg[rows_[:, None], runner.begin_suppress[None, :]] = -math.inf
                lps = F.log_softmax(lg, -1)
                rt = torch.from_numpy(rt_all[a:a + 2048]).to(dev)
                lp[a:a + 2048, li] = lps.gather(1, rt[:, None]).squeeze(1).cpu().numpy()
                top[a:a + 2048, li] = (lps.argmax(-1) == rt).cpu().numpy()
        print(f"[10] lens layer {layer}/{n_dec}", flush=True)
    bad = ref_tok < 0
    lp[bad], top[bad] = np.nan, False
    return lp, top


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-words", type=int, default=80000)
    ap.add_argument("--n-boot", type=int, default=200, help="bootstrap draws per layer")
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("10", cfg, title="Where in the decoder does the accent penalty appear? (logit lens)")
    rep.add("Status", "**Exploratory and descriptive.** See the script's docstring for how to read it.")
    if cfg.family != "whisper":
        rep.add("Skipped", "Whisper only: the logit lens reads decoder layers through the output layer.")
        return rep.finish()
    lay = stored_layers(cfg, "fixed").get("pre", [])
    out = lens_words(cfg, rep, args.max_words, cfg.seed)
    if out is None:
        rep.add("Skipped", "This run has no L2-ARCTIC data.")
        return rep.finish()
    W, utts = out
    from aes.decode.driver import make_runner
    runner = make_runner(cfg)
    layers = list(range(runner.n_dec + 1))
    if sorted(lay) != layers:
        rep.check("all decoder layers stored", False, f"stored {sorted(lay)}; needs acts.all_layers")
        return rep.finish()
    W = pd.concat([W[W.corpus == c] for c in W.corpus.unique()], ignore_index=True)  # attach_hidden order
    ref_tok, first = token_ids(cfg, runner, W, utts)
    lp, top = lens(cfg, runner, W, ref_tok, first, layers)
    fin_ok = top[W.status.to_numpy() == "hit", -1].mean()
    rep.check("final layer reproduces the recognized word for correct words", fin_ok >= 0.99, f"{fin_ok:.4f}")
    counts = W.groupby(["cls", "status"]).size().unstack(fill_value=0).reset_index()
    rep.add_table("Words used (prefix-clean, matched positions)", counts)

    # ---- C - N (and D - C) per layer, matched like Stage 8, two-level bootstrap
    rows = []
    for li, layer in enumerate(layers):
        W["_lp"], W["_top"] = lp[:, li], top[:, li].astype(float)
        for col, name in (("_lp", "lp_ref"), ("_top", "top1_ref")):
            means = W.groupby("cls")[col].mean()
            for a, b in (("C", "N"), ("D", "C")):
                d = W[W.cls.isin([a, b])]
                pt, lo, hi, p = s8.boot(d, lambda x, c=col, a=a, b=b: s8.matched_diff(x, c, a, b), args.n_boot,
                                        cfg.seed)
                rows.append({"layer": layer, "depth": layer / runner.n_dec, "measure": name,
                             "contrast": f"{a} - {b}", "gap": pt, "ci_lo": lo, "ci_hi": hi, "p_boot": p,
                             "mean_N": means.get("N"), "mean_C": means.get("C"), "mean_D": means.get("D")})
        print(f"[10] bootstrap layer {layer}", flush=True)
    T = pd.DataFrame(rows)
    write_table(T, rep.dir / "gap_by_layer")

    # ---- summaries: where does the C - N gap open, relative to where the word becomes readable?
    cn = T[T.contrast == "C - N"]
    top_n = cn[cn.measure == "top1_ref"].set_index("layer").mean_N
    readable = int(top_n.index[(top_n >= 0.5 * top_n.iloc[-1]).to_numpy()].min())
    summ = {"n_layers": runner.n_dec, "readable_layer": readable}
    lines = []
    for meas in ("lp_ref", "top1_ref"):
        g = cn[cn.measure == meas].set_index("layer")
        fin = g.gap.iloc[-1]
        at_read = g.gap.loc[readable]
        q = {f"gap_at_{int(f * 100)}pct_depth": float(g.gap.loc[int(round(f * runner.n_dec))])
             for f in (0.25, 0.5, 0.75)}
        share = float(at_read / fin) if fin else float("nan")
        summ[meas] = {"final_gap": float(fin), "final_ci": [float(g.ci_lo.iloc[-1]), float(g.ci_hi.iloc[-1])],
                      "gap_at_readable_layer": float(at_read), "share_of_final_gap_at_readable_layer": share, **q}
        lines.append(f"- {meas}: final gap {fin:.4f} [{g.ci_lo.iloc[-1]:.4f}, {g.ci_hi.iloc[-1]:.4f}]; at layer "
                     f"{readable} (where native words first become readable) {at_read:.4f}, "
                     f"{share:.0%} of the final gap.")
    show = T[T.layer.isin(sorted({0, readable, *[int(round(f * runner.n_dec)) for f in (.25, .5, .75, 1)]}))]
    rep.add_table("Gap per layer (selected layers; all layers in gap_by_layer.csv)", show.round(4),
                  note="lp_ref: log-probability of the reference word's first token. top1_ref: share of words "
                       "where it is the top prediction. C - N below zero = correctly pronounced non-native words "
                       "are predicted less well than native ones at that layer.")
    rep.add("Where the gap opens", f"Native words first become readable (top-1 for at least half as many words as "
                                   f"at the output) at layer {readable} of {runner.n_dec}.\n\n" + "\n".join(lines))
    s = summ["top1_ref"]
    fin_sig = s["final_ci"][1] < 0
    if not fin_sig:
        verdict = "No clear C - N gap at the output layer for prefix-clean words; nothing to locate."
    elif s["share_of_final_gap_at_readable_layer"] >= 0.5:
        verdict = ("The gap is already present when the word first becomes readable in the decoder (at least half "
                   "of its final size). The decoder receives weaker evidence for correctly pronounced accented "
                   "words from the start, which points to the audio encoder or the first cross-attention reads, "
                   "not to later layers overriding the audio.")
    else:
        verdict = ("The gap is small when the word first becomes readable and grows in later layers. The penalty "
                   "arises late in the decoder, where audio evidence and the language prior are combined.")
    rep.add("Verdict", verdict + " This is descriptive; Stage 11 tests the decoder side causally.")
    summ["verdict"] = verdict
    write_json(summ, rep.dir / "summary.json")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, meas in zip(axes, ("lp_ref", "top1_ref")):
            g = cn[cn.measure == meas]
            ax.plot(g.layer, g.gap, marker=".", label="C - N")
            ax.fill_between(g.layer, g.ci_lo, g.ci_hi, alpha=0.2)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(readable, ls=":", color="grey")
            ax.set_title(f"{meas}: correctly pronounced non-native minus native")
            ax.set_xlabel("decoder layer")
        fig.tight_layout()
        fig.savefig(rep.dir / "gap_by_layer.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        rep.add("Figure", f"not drawn: {e}")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
