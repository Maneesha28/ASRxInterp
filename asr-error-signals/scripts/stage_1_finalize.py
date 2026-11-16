#!/usr/bin/env python
"""Stage 1+2 acceptance tests (A1-A5, B1-B4), group WER table, reference group, review files."""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from aes.acts.store import available_layers, shard_dirs
from aes.align.align import corpus_counts
from aes.config import load_config
from aes.data.groups import assign_groups
from aes.data.manifest import load_manifests
from aes.decode.driver import load_stage1, shard_done, shard_plan
from aes.io import write_json, write_table
from aes.runlog import Report, seed_everything

OLDER_CORPORA = {"l2arctic", "cmu_arctic", "cv_matched", "coraal", "edacc"}


def wer_table(utts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = utts.groupby(by, dropna=False).agg(
        speakers=("spk", "nunique"), utterances=("utt_id", "size"), ref_words=("n_ref_words", "sum"),
        subs=("subs", "sum"), dels=("dels", "sum"), ins=("ins", "sum")).reset_index()
    g["wer"] = (g.subs + g.dels + g.ins) / g.ref_words.clip(lower=1)
    return g


def whisper_norm_wer(utts: pd.DataFrame, raw_refs: pd.Series, ckpt: str) -> float:
    import jiwer
    from transformers import WhisperTokenizer
    tok = WhisperTokenizer.from_pretrained(ckpt)
    refs = [tok.normalize(r) for r in raw_refs]
    hyps = [tok.normalize(h) for h in utts["hyp_text"]]
    keep = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    errs = n = 0
    for r, h in keep:
        if h.strip():
            o = jiwer.process_words(r, h)
            errs += o.substitutions + o.deletions + o.insertions
        else:
            errs += len(r.split())
        n += len(r.split())
    return errs / max(n, 1)


def review_file(words: pd.DataFrame, dels: pd.DataFrame, utts: pd.DataFrame, n: int, seed: int) -> str:
    sel = utts.sample(n=min(n, len(utts)), random_state=seed)
    out = []
    for u in sel.itertuples():
        w = words[words.utt_id == u.utt_id].sort_values("word_idx")
        d = dels[dels.utt_id == u.utt_id]
        marks = []
        for r in w.itertuples():
            if r.error_type == "hit":
                marks.append(r.word_norm)
            elif r.error_type == "sub":
                marks.append(f"[{r.word_norm}->{r.ref_word}]")
            else:
                marks.append(f"[+{r.word_norm}]")
        out.append(f"### {u.utt_id}\n- REF: {u.ref_norm}\n- HYP: {u.hyp_text}\n- ALIGNED: {' '.join(marks)}"
                   + (f"\n- DELETED: {', '.join(d.ref_word)}" if len(d) else "")
                   + "\n- LABEL OK? [ ]  (mark spelling variants / name spellings counted as errors)\n")
    return "\n".join(out)


def token_spotcheck(cfg, utts: pd.DataFrame, words: pd.DataFrame, n: int = 20) -> str:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model)
    out = []
    for u in utts.head(n).itertuples():
        S = list(u.tokens)
        w = words[words.utt_id == u.utt_id]
        pre = {int(a) - 1: i for a, i in zip(w.tok_start, w.word_idx)}
        post = {int(z): i for z, i in zip(w.tok_end, w.word_idx)}
        span = {p: i for a, z, i in zip(w.tok_start, w.tok_end, w.word_idx) for p in range(int(a), int(z) + 1)}
        lines = [f"### {u.utt_id}", "", "| t | id | token | in word | pre of | post of |", "| --- | --- | --- | --- | --- | --- |"]
        for t, tid in enumerate(S):
            s = tok.convert_ids_to_tokens(int(tid))
            lines.append(f"| {t} | {tid} | `{s}` | {span.get(t, '')} | {pre.get(t, '')} | {post.get(t, '')} |")
        out.append("\n".join(lines))
    return ("The hidden state at index t predicts token t+1. `pre` of word w is t = tok_start-1, `post` is "
            "t = tok_end. Check 20 utterances by hand.\n\n" + "\n\n".join(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("1", cfg, title="Decode, align, label; hidden states and ablations")
    plan = shard_plan(cfg)
    missing = [(c, i) for c, i, _ in plan if not shard_done(cfg, c, i)]
    if not rep.check("all shards finished", not missing, f"{len(plan) - len(missing)}/{len(plan)}"):
        return rep.finish()

    words, dels, utts, stats = load_stage1(cfg)
    man = load_manifests(cfg.paths, cfg.corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    man["group"] = assign_groups(man, cfg.group_scheme)
    utts = utts.merge(man[["utt_id", "spk", "split", "group", "native", "ref_text"]], on="utt_id", how="left")
    sdf = pd.DataFrame(stats)
    is_whisper = cfg.family == "whisper"

    # ---------------- A2 counts
    for c in cfg.corpora:
        w, d, u = words[words.corpus == c], dels[dels.corpus == c], utts[utts.corpus == c]
        tab = {"hits": int((w.error_type == "hit").sum()), "subs": int((w.error_type == "sub").sum()),
               "ins": int((w.error_type == "ins").sum()), "dels": len(d)}
        jw = corpus_counts([r.split() for r in u.ref_norm], [h.split() for h in u.hyp_norm])
        rep.check(f"A2 counts {c}", tab == jw, f"tables={tab} jiwer={jw}")

    # ---------------- A3 coverage
    rep.check("A3 token coverage", int(sdf.a3_ok.sum()) == int(sdf.a3_total.sum()),
              f"{int(sdf.a3_ok.sum())}/{int(sdf.a3_total.sum())} utterances; "
              f"{int(sdf.dropped_words.sum())} words dropped as empty after normalization")

    # ---------------- A4 review files
    for c in cfg.corpora:
        txt = review_file(words[words.corpus == c], dels[dels.corpus == c], utts[utts.corpus == c],
                          cfg.checks["a4_n_utts"], cfg.seed)
        (rep.dir / f"a4_review_{c}.md").write_text(txt)
    rep.check("A4 spot-check files written", True, "a4_review_<corpus>.md; **human review required**", kind="info")

    # ---------------- A5 group table, reference group
    gw = wer_table(utts, ["corpus", "split", "group"])
    gw_all = wer_table(utts, ["group"]).assign(corpus=cfg.corpus_set, split="all")
    gtab = pd.concat([gw, gw_all], ignore_index=True)
    gtab.insert(0, "model", cfg.model)
    write_table(gtab, rep.dir / "group_wer")
    rep.add_table("A5: WER per group, split and corpus", gtab.round(4))
    rep.check("A5 group table", True, "group_wer.parquet/csv", kind="info")
    dev = wer_table(utts[utts.split == "development"], ["group"]).dropna(subset=["group"])
    ref_group = dev.sort_values("wer").iloc[0]["group"] if len(dev) else None
    write_json({"model": cfg.model, "corpus_set": cfg.corpus_set, "scheme": cfg.group_scheme,
                "reference_group": ref_group, "dev_wer": dict(zip(dev.group, dev.wer))},
               cfg.paths.words / cfg.model_tag / f"reference_group_{cfg.corpus_set}_{cfg.group_scheme}.json")
    rep.add("Reference group", f"Lowest development WER: **{ref_group}** ({cfg.group_scheme} scheme)")

    # ---------------- normalizer cross-check
    for c in cfg.corpora:
        u = utts[utts.corpus == c]
        ours = (u.subs.sum() + u.dels.sum() + u.ins.sum()) / max(u.n_ref_words.sum(), 1)
        try:
            theirs = whisper_norm_wer(u, u.ref_text, cfg.model if is_whisper else cfg.checks.get("normalizer_tokenizer", "openai/whisper-small"))
            diff = abs(ours - theirs)
            rep.check(f"WER normalizer cross-check {c}", diff <= cfg.checks["wer_normalizer_max_diff"],
                      f"ours={ours:.4f} whisper-normalizer={theirs:.4f} diff={diff:.4f} (limit 0.01; investigate if over)")
        except Exception as e:  # noqa: BLE001
            rep.check(f"WER normalizer cross-check {c}", False, f"could not compute: {e}")

    # ---------------- A1
    nat = utts[utts.native == True]  # noqa: E712
    non = utts[utts.native == False]  # noqa: E712
    wn = (nat.subs.sum() + nat.dels.sum() + nat.ins.sum()) / max(nat.n_ref_words.sum(), 1) if len(nat) else np.nan
    wnn = (non.subs.sum() + non.dels.sum() + non.ins.sum()) / max(non.n_ref_words.sum(), 1) if len(non) else np.nan
    a1 = cfg.a1
    detail = f"native WER={wn:.4f} (limit {a1['max_native_wer']}), non-native WER={wnn:.4f} (limit {a1['max_nonnative_wer']})"
    if a1["enforce"]:
        rep.check("A1 error-rate sanity", (wn <= a1["max_native_wer"]) and (wnn <= a1["max_nonnative_wer"]), detail)
    else:
        rep.check("A1 error-rate sanity", None, detail + "; thresholds are defined for whisper-large-v3, "
                  "enforced in the large-v3 A1 run", kind="info")

    # ---------------- B1-B4
    if is_whisper:
        b1 = sdf.b1_match.sum() / max(sdf.b1_total.sum(), 1)
        rep.check("B1 forcing reproduces decoding", b1 >= 0.999, f"{b1:.5f} of {int(sdf.b1_total.sum())} positions")
        tol_mean, tol_p99 = cfg.checks.get("b2_mean_tol", 0.01), cfg.checks.get("b2_p99_tol", 0.1)
        if any(sdf.dtype.astype(str).str.contains("float32")):
            tol_mean, tol_p99 = 1e-3, 1e-2
        b2m, b2p = sdf.b2_mean_absdiff.dropna().max(), sdf.b2_p99_absdiff.dropna().max()
        rep.check("B2 forced log-probs match generation", (b2m <= tol_mean) and (b2p <= tol_p99),
                  f"worst-shard mean |dlp|={b2m:.2e} (tol {tol_mean}), p99={b2p:.2e} (tol {tol_p99}), "
                  f"max={sdf.b2_max_absdiff.dropna().max():.2e}; {int(sdf.b2_n_tokens.sum())} tokens")
    if cfg.acts["enabled"]:
        ok, bad = True, []
        for c in cfg.corpora:
            for sd in shard_dirs(cfg.paths.acts, cfg.model_tag, c):
                i = int(sd.name.split("_")[1])
                ix = pd.read_parquet(sd / "fixed" / "index.parquet")
                w = words[(words.corpus == c) & (words.shard == i)][["utt_id", "word_idx"]].reset_index(drop=True)
                same = len(ix) == len(w) and (ix.utt_id.values == w.utt_id.values).all() and \
                    (ix.word_idx.values == w.word_idx.values).all()
                if not same:
                    ok = False
                    bad.append(f"{c}/{sd.name}")
        rep.check("B3 stored rows equal word-table rows", ok, "; ".join(bad) or f"{len(words)} rows")
        sw = int(sdf.sweep_rows.fillna(0).sum())
        rep.add("Sweep subset", f"{sw} words in the all-layer sweep subset (cap {cfg.acts['sweep_cap_words']} "
                "applied in Stage 3)")
    if is_whisper and cfg.ablation["enabled"]:
        real = np.average(sdf.lp_real_mean, weights=sdf.n_words.clip(lower=1))
        for k in ("sil", "avg"):
            ab = np.average([d.get(k, np.nan) for d in sdf.lp_abl_mean], weights=sdf.n_words.clip(lower=1))
            drop = real - ab
            rep.check(f"B4 ablation bites ({k})", drop >= cfg.checks.get("b4_min_drop", 0.5),
                      f"mean lp real={real:.3f} ablated={ab:.3f} drop={drop:.3f} nats (min 0.5)")

    # ---------------- summary tables
    et = words.groupby(["corpus", "error_type"]).size().unstack(fill_value=0)
    rep.add_table("Word counts by error type", et.reset_index())
    rep.add("Implementation notes",
            "- snr_est: percentile-energy SNR (90th/10th percentile of 25 ms frame energy), the plan names no estimator.\n"
            "- Teacher-forced pass feeds the full sequence S including end-of-text; positions used are identical to S[:-1].\n"
            "- Fixed depths map to hidden-state indices by rounding half up; stored layers: "
            f"{available_layers(cfg.paths.acts, cfg.model_tag, cfg.corpora[0]) if cfg.acts['enabled'] else 'n/a'}.\n"
            "- Ablation columns carry a suffix: `_sil` (30 s silence) and `_avg` (mean development encoder output).\n"
            "- `prior_lp_reference`: reference word's first sub-token, with leading space and initial capital copied "
            "from the produced word.")
    older = sorted(set(cfg.corpora) & OLDER_CORPORA)
    if older:
        rep.add("Training-data overlap", f"Whisper's training data is not public; {', '.join(older)} predate the "
                "checkpoints and may be in it.")
    if is_whisper:
        (rep.dir / "token_spotcheck.md").write_text(token_spotcheck(cfg, utts, words))
        rep.check("token-by-token spot check file", True, "token_spotcheck.md (20 utterances); **check by hand**",
                  kind="info")
    if int(sdf.no_eos.sum()):
        rep.add("Truncated hypotheses", f"{int(sdf.no_eos.sum())} hypotheses hit max_new_tokens without end-of-text.")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
