#!/usr/bin/env python
"""Stage 8 (exploratory, CPU only): is the model penalized for accent, or only for mispronunciation?

The decisive test for the project's framing. L2-ARCTIC annotators marked every mispronounced
phone in about 150 utterances per speaker. A word with no marked phone is "canonical": the
speaker pronounced it correctly at the phone level. All speakers read the same ARCTIC prompts,
so each canonical non-native word can be compared with native readings of the SAME word at the
SAME position of the SAME sentence (a "matched position", key = sentence_id + reference index).

Three groups of words:
  N  native (CMU ARCTIC; assumed canonical, there are no native annotations)
  C  non-native, canonical (annotated, no mispronounced phone in the word)
  D  non-native, deviant (annotated, at least one mispronounced phone); used as a check only

Primary outcomes, fixed before looking at the data (C minus N at matched positions):
  P1 error rate                 is a correctly pronounced non-native word wrong more often?
  P2 prior-completed share      among substitution errors, does the language prior fill in the
                                word more often (Stage 5 regime, same threshold as Stage 5)?
  P3 audio reliance             for correctly recognized words whose text prefix is identical
                                (every earlier word right), how much does the prediction change
                                when the audio is removed (KL divergence, log10)? Lower = the
                                model relies less on the audio.
Reading the result: a positive P1 that holds against every native speaker separately means a
penalty for accent beyond mispronunciation. P2 > 0 or P3 < 0 gives the mechanism (the model
trusts accented audio less and falls back on its prior). If P1 is near zero, the group gap is
explained by mispronunciation, and the "prior completion" finding is the expected effect of
less clear audio.

Secondary: silent errors (substitutions at confidence >= 0.9), D minus C (validates the
annotation mapping; should be clearly positive), the effect of mispronounced NEIGHBOURING words
on canonical words (accent in context), and the per-speaker trend with accent strength.

Caveats printed in the report: "canonical" is phone-level only (vowel quality and prosody are
not annotated); the native side has 4 speakers, so each native speaker is also used alone.
Speakers of both splits are used by default (--split all), because the native side is so small;
this is an exploratory analysis, not one of the plan's confirmatory outcomes.

Usage: python scripts/stage_8_accent_penalty.py --config configs/pilot_whisper_large_v3.yaml
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from aes.config import load_config
from aes.data.builders import l2arctic_annotation_path
from aes.data.groups import assign_groups
from aes.data.manifest import load_manifests
from aes.decode.driver import load_stage1
from aes.io import write_json, write_table
from aes.patching.regimes import add_prior_support, classify, map_annotation_to_ref, parse_l2arctic_textgrid
from aes.runlog import Report, seed_everything

CONF_SILENT = 0.9
PRIMARY = [("P1", "err", "error rate (substitution or deletion)"),
           ("P2", "prior_completed", "share of substitution errors that are prior-completed"),
           ("P3", "log_audio_dep", "audio reliance, log10 KL(real || audio removed), prefix-identical correct words")]
SECONDARY = [("S1", "silent_err", f"silent error rate (substitution with confidence >= {CONF_SILENT})"),
             ("S2", "sub", "substitution rate")]


# ------------------------------------------------------------------ data
def manifest(cfg):
    man = load_manifests(cfg.paths, cfg.corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    man["group"] = assign_groups(man, cfg.group_scheme)
    return man


def reference_table(cfg, man):
    """One row per reference word: hit, sub or del, with confidence and audio-reliance columns."""
    words, dels, utts, _ = load_stage1(cfg)
    words = add_prior_support(words)
    has_abl = "prior_support_sil" in words and "audio_dep_sil" in words
    if has_abl:
        # Stage 5 threshold: median audio_dep among development substitution errors
        wm = words.merge(man[["utt_id", "split"]], on="utt_id")
        cut = wm.loc[(wm.error_type == "sub") & (wm.split == "development"), "audio_dep_sil"].median()
        words["regime"] = classify(words, "sil", cut)
    # prefix-identical: this hypothesis word sits at the same index as its reference word, and every
    # earlier hypothesis word is a hit (so no earlier error, insertion or deletion)
    words = words.sort_values(["utt_id", "word_idx"])
    words["n_bad_before"] = (words.error_type != "hit").astype(int).groupby(words.utt_id).cumsum() \
        - (words.error_type != "hit").astype(int)
    words["prefix_clean"] = (words.n_bad_before == 0) & (words.word_idx == words.ref_idx)
    keep = ["utt_id", "ref_idx", "word_idx", "error_type", "conf_min", "prefix_clean"] + \
           (["regime", "prior_support_sil", "audio_dep_sil"] if has_abl else [])
    r = words[words.ref_idx >= 0][keep].rename(columns={"error_type": "status"})
    d = dels[["utt_id", "ref_idx"]].assign(status="del", conf_min=np.nan, prefix_clean=False)
    ref = pd.concat([r, d], ignore_index=True)
    ref = ref.drop_duplicates(["utt_id", "ref_idx"])
    refn = utts.drop_duplicates("utt_id").set_index("utt_id").ref_norm
    ref["ref_word"] = [refn.get(u, "").split()[i] if i < len(refn.get(u, "").split()) else None
                       for u, i in zip(ref.utt_id, ref.ref_idx)]
    return ref, has_abl, refn


def deviant_flags(ann_utts: pd.DataFrame, refn: pd.Series) -> tuple[dict, int]:
    """(utt_id, ref_idx) -> 1 deviant / 0 canonical, from the L2-ARCTIC TextGrids."""
    out, fail = {}, 0
    for u, path in zip(ann_utts.utt_id, ann_utts.audio_path):
        try:
            tg = parse_l2arctic_textgrid(l2arctic_annotation_path(path))
            m = map_annotation_to_ref(tg, refn.loc[u].split())
        except Exception as e:  # noqa: BLE001
            fail += 1
            if fail <= 5:
                print(f"[8] annotation not read for {u}: {e}", flush=True)
            continue
        for i, dev in m.items():
            out[(u, i)] = int(dev)
    return out, fail


# ------------------------------------------------------------------ word classes (shared with Stages 10 and 11)
def classified_words(cfg, rep, split: str = "all", keep_unchecked_natives: bool = False):
    """One row per reference word of native and annotated non-native utterances, with its class
    (N native, C canonical non-native, D deviant non-native), outcomes and matching key.
    Returns (None, False) if the run has no L2-ARCTIC data.

    Corpora with a word-label file (Speech Accent Archive): a word of a transcribed speaker counts only
    if it lined up with the text (label file column `broad` present), for natives and non-natives alike,
    so a word the speaker skipped or misread is not scored as a model error. Natives without a phonetic
    transcription cannot be checked this way (native_checked = False); they are dropped unless
    keep_unchecked_natives, and used only in Stage 8's robustness table."""
    man = manifest(cfg)
    label_files = {c: cfg.paths.outputs / "word_labels" / f"{c}.parquet" for c in set(man.corpus) if c != "l2arctic"}
    label_files = {c: f for c, f in label_files.items() if f.exists()}
    if "l2arctic" not in set(man.corpus) and not label_files:
        return None, False
    ref, has_abl, refn = reference_table(cfg, man)
    cols = ["utt_id", "spk", "split", "group", "corpus", "sentence_id", "has_phone_annotation", "audio_path",
            "first_language"] + (["dialect_region"] if "dialect_region" in man else [])
    ref = ref.merge(man[cols], on="utt_id")
    if split != "all":
        ref = ref[ref.split == split]

    ann_utts = man[man.has_phone_annotation.fillna(False).astype(bool) & man.utt_id.isin(ref.utt_id)
                   & (man.corpus == "l2arctic")].drop_duplicates("utt_id")
    flags, n_fail = deviant_flags(ann_utts, refn) if len(ann_utts) else ({}, 0)
    if len(ann_utts):
        rep.check("annotations read", n_fail == 0 and len(flags) > 0,
                  f"{len(ann_utts) - n_fail} of {len(ann_utts)} annotated utterances read; {len(flags)} words mapped")
    # other corpora: word labels written by their preparation script (e.g. scripts/saa_prepare.py --step labels)
    extra, usable, labeled_utts = {}, set(), set()
    for c, f in label_files.items():
        L = pd.read_parquet(f)
        L = L[L.utt_id.isin(set(ref.utt_id))]
        labeled_utts |= set(L.utt_id)
        if "broad" in L:
            ok = L.broad.notna()
            usable |= set(zip(L.utt_id[ok], L.ref_idx[ok].astype(int)))
        else:
            usable |= set(zip(L.utt_id, L.ref_idx.astype(int)))
        L = L[L.deviant.notna()]
        flags.update({(u, int(i)): int(d) for u, i, d in zip(L.utt_id, L.ref_idx, L.deviant)})
        if "narrow_excess" in L:
            extra.update({(u, int(i)): v for u, i, v in zip(L.utt_id, L.ref_idx, L.narrow_excess)})
        rep.check(f"word labels read ({c})", len(L) > 0, f"{len(L)} labeled words from `{f}`")
    ref["deviant"] = [flags.get((u, i), np.nan) for u, i in zip(ref.utt_id, ref.ref_idx)]
    if extra:
        ref["narrow_excess"] = [extra.get((u, i), np.nan) for u, i in zip(ref.utt_id, ref.ref_idx)]
    ref["cls"] = np.where(ref.group == "native", "N",
                          np.where(ref.deviant == 0, "C", np.where(ref.deviant == 1, "D", None)))
    ref = ref[ref.cls.notna()].copy()
    if label_files:
        in_lab = ref.corpus.isin(list(label_files))
        checked = ref.utt_id.isin(labeled_utts)
        ok = np.array([(u, int(i)) in usable for u, i in zip(ref.utt_id, ref.ref_idx)], bool)
        nat = ref.cls == "N"
        ref["native_checked"] = np.where(in_lab & nat, checked, np.nan).astype(object)
        drop = in_lab & nat & checked & ~ok                      # skipped or garbled by a transcribed native
        n_unc = int((in_lab & nat & ~checked).sum())
        rep.add("Words of transcribed speakers that did not line up with the text",
                f"{int(drop.sum())} native words dropped (non-native words need a label anyway). "
                f"Natives without a phonetic transcription: {n_unc} words "
                f"({'kept' if keep_unchecked_natives else 'set aside for the robustness table'}).")
        ref = ref[~drop & (keep_unchecked_natives | ~(in_lab & nat & ~checked))].copy()

    # per-word outcomes
    ref["err"] = (ref.status != "hit").astype(float)
    ref["sub"] = (ref.status == "sub").astype(float)
    ref["silent_err"] = ((ref.status == "sub") & (ref.conf_min >= CONF_SILENT)).astype(float)
    if has_abl:
        ref["prior_completed"] = np.where(ref.status == "sub", (ref.regime == "prior-completed").astype(float), np.nan)
        ok = (ref.status == "hit") & ref.prefix_clean & ref.audio_dep_sil.notna()
        ref["log_audio_dep"] = np.where(ok, np.log10(ref.audio_dep_sil.clip(lower=1e-6)), np.nan)
    ref["key"] = ref.sentence_id.astype(str) + "#" + ref.ref_idx.astype(str)
    return ref, has_abl


def matched_positions(ref: pd.DataFrame):
    """Rows at keys read by native speakers AND by annotated non-native speakers, with key_code."""
    keys_n = set(ref.loc[ref.cls == "N", "key"])
    keys_c = set(ref.loc[ref.cls.isin(["C", "D"]), "key"])
    m = ref[ref.key.isin(keys_n & keys_c)].copy()
    m["key_code"] = pd.factorize(m.key)[0]
    return m, keys_n, keys_c


# ------------------------------------------------------------------ estimators
def matched_diff(df: pd.DataFrame, col: str, a: str = "C", b: str = "N") -> float:
    """Mean of `col` for word class a minus class b, compared within matched positions (key) and
    averaged over keys with weight nA*nB/(nA+nB). Rows with NaN in col are ignored."""
    x = df[df.cls.isin([a, b]) & df[col].notna()]
    if x.empty:
        return float("nan")
    k = x.key_code.to_numpy()
    isa = (x.cls == a).to_numpy()
    v = x[col].to_numpy(float)
    K = k.max() + 1
    na, nb = np.bincount(k[isa], minlength=K), np.bincount(k[~isa], minlength=K)
    sa, sb = np.bincount(k[isa], v[isa], K), np.bincount(k[~isa], v[~isa], K)
    ok = (na > 0) & (nb > 0)
    if not ok.any():
        return float("nan")
    w = na[ok] * nb[ok] / (na[ok] + nb[ok])
    return float(np.sum(w * (sa[ok] / na[ok] - sb[ok] / nb[ok])) / w.sum())


def plain_diff(df: pd.DataFrame, col: str, a: str = "C", b: str = "N") -> float:
    x = df[df[col].notna()]
    return float(x.loc[x.cls == a, col].mean() - x.loc[x.cls == b, col].mean())


def boot(df, fn, nb, seed, alpha=0.05):
    """Two-level (hierarchical) bootstrap: within each word class, resample speakers, then resample
    each drawn speaker's utterances. With only 4 native speakers, resampling speakers alone hides
    the word-level noise and gives intervals that are too narrow (a synthetic null test showed
    false positives); the second level puts that noise back."""
    df = df.reset_index(drop=True)
    plan = []  # per class: list of speakers, each a list of row-index arrays (one per utterance)
    for _, dc in df.groupby("cls"):
        plan.append([[du.index.to_numpy()[pos] for pos in du.groupby("utt_id").indices.values()]
                     for _, du in dc.groupby("spk")])
    rng = np.random.default_rng(seed)
    dist = []
    for _ in range(nb):
        parts = []
        for spk in plan:
            for j in rng.integers(0, len(spk), len(spk)):
                utt = spk[j]
                parts.extend(utt[k] for k in rng.integers(0, len(utt), len(utt)))
        dist.append(fn(df.iloc[np.concatenate(parts)]))
    d = np.array(dist, float)
    d = d[~np.isnan(d)]
    pt = fn(df)
    if not len(d):
        return pt, float("nan"), float("nan"), float("nan")
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return pt, float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)), p


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="all", choices=["all", "development", "confirmation"])
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    nb = args.n_boot or cfg.probes["n_boot"]
    rep = Report("8", cfg, title="Accent penalty beyond mispronunciation (decisive test)")
    rep.add("Status", "**Exploratory.** Not one of the plan's confirmatory outcomes. Speakers used: "
            f"`{args.split}`. Primary outcomes P1-P3 were fixed before the data were looked at; "
            "see the script's docstring for how to read them.")

    ref_all, has_abl = classified_words(cfg, rep, args.split, keep_unchecked_natives=True)
    if ref_all is None:
        rep.add("Skipped", "This run has no L2-ARCTIC data.")
        return rep.finish()
    unchecked = ref_all.get("native_checked", pd.Series(np.nan, index=ref_all.index)).eq(False)
    ref = ref_all[~unchecked].copy()
    m, keys_n, keys_c = matched_positions(ref)
    counts = (m.groupby("cls").agg(words=("key", "size"), positions=("key", "nunique"), speakers=("spk", "nunique"),
                                   errors=("err", "sum"), subs=("sub", "sum")).reset_index())
    write_table(counts, rep.dir / "counts")
    rep.add_table("Words at matched positions (N native, C canonical non-native, D deviant non-native)", counts)
    rep.check("enough matched data", counts.set_index("cls").reindex(["N", "C"]).words.min() >= 1000,
              f"{len(keys_n & keys_c)} matched positions", kind="info", blocking=False)

    # ------------------------------------------------ primary and secondary outcomes
    rows = []
    outcomes = PRIMARY + SECONDARY
    for tag, col, desc in outcomes:
        if col not in m:
            rows.append({"id": tag, "outcome": desc, "status": "not available for this model"})
            continue
        means = m.groupby("cls")[col].mean()
        # P2 (and silent share) are too sparse for within-position matching on the native side:
        # natives rarely err at a given position, so compare plainly over all matched positions.
        fn_cn = (lambda d, c=col: plain_diff(d, c)) if col == "prior_completed" else (lambda d, c=col: matched_diff(d, c))
        sub_cn = m[m.cls.isin(["C", "N"])]
        pt, lo, hi, p = boot(sub_cn, fn_cn, nb, cfg.seed)
        rows.append({"id": tag, "outcome": desc, "contrast": "C - N", "estimate": pt, "ci_lo": lo, "ci_hi": hi,
                     "p_boot": p, "mean_N": means.get("N"), "mean_C": means.get("C"), "mean_D": means.get("D"),
                     "matched": col != "prior_completed", "n_N": int(sub_cn[sub_cn.cls == "N"][col].notna().sum()),
                     "n_C": int(sub_cn[sub_cn.cls == "C"][col].notna().sum())})
        sub_dc = m[m.cls.isin(["C", "D"])]
        fn_dc = (lambda d, c=col: plain_diff(d, c, "D", "C")) if col == "prior_completed" \
            else (lambda d, c=col: matched_diff(d, c, "D", "C"))
        pt, lo, hi, p = boot(sub_dc, fn_dc, nb, cfg.seed)
        rows.append({"id": tag, "outcome": desc, "contrast": "D - C (check)", "estimate": pt, "ci_lo": lo,
                     "ci_hi": hi, "p_boot": p, "matched": col != "prior_completed"})
    res = pd.DataFrame(rows)
    write_table(res, rep.dir / "decisive_tests")
    rep.add_table("Primary (P) and secondary (S) outcomes", res.round(4),
                  note="C - N: correctly pronounced non-native words minus native words at the same sentence "
                       "positions. Intervals: two-level bootstrap (speakers, then their utterances), done "
                       "separately for each word class. D - C checks the annotation mapping: mispronounced words should do worse.")

    # ------------------------------------------------ robustness: each native speaker alone
    lono = []
    for s in sorted(m.loc[m.cls == "N", "spk"].unique()):
        d = m[(m.cls == "C") | (m.spk == s)]
        for tag, col, desc in outcomes:
            if col not in d:
                continue
            est = plain_diff(d, col) if col == "prior_completed" else matched_diff(d, col)
            lono.append({"native_speaker": s, "id": tag, "estimate_C_minus_this_native": est})
    lono = pd.DataFrame(lono)
    if len(lono):
        piv = lono.pivot(index="id", columns="native_speaker", values="estimate_C_minus_this_native").reset_index()
        write_table(piv, rep.dir / "each_native_speaker")
        if lono.native_speaker.nunique() <= 12:
            rep.add_table("C - N against each native speaker alone (the result should not hinge on one voice)",
                          piv.round(4))
        else:
            sm = lono.groupby("id").estimate_C_minus_this_native.agg(
                n_native_speakers="size", share_positive=lambda v: float((v > 0).mean()), min="min",
                median="median", max="max").reset_index()
            rep.add_table("C - N against each native speaker alone, summarized over the native speakers "
                          "(full table in each_native_speaker.csv)", sm.round(4))

    # ------------------------------------------------ accent in context (canonical words only)
    c = ref[ref.cls.isin(["C", "D"])].sort_values(["utt_id", "ref_idx"]).copy()
    c["dev0"] = c.deviant.astype(float)
    g = c.groupby("utt_id").dev0
    c["n_dev_neighbours"] = sum(g.shift(s).fillna(0) for s in (-2, -1, 1, 2))
    c["utt_dev_share"] = g.transform("mean")
    spk_rate = c.groupby("spk").dev0.mean()
    c["spk_dev_rate"] = c.spk.map(spk_rate)
    from wordfreq import zipf_frequency
    c["word_freq"] = [zipf_frequency(w or "", "en") for w in c.ref_word]
    c["word_len"] = c.ref_word.fillna("").str.len()
    cc = c[c.cls == "C"]
    ctx = []
    try:
        import statsmodels.api as sm
        for col, fam in (("err", "logit"), ("log_audio_dep", "ols")):
            if col not in cc:
                continue
            d = cc.dropna(subset=[col])
            X = sm.add_constant(d[["n_dev_neighbours", "spk_dev_rate", "word_freq", "word_len"]].astype(float))
            mod = sm.Logit(d[col].astype(float), X) if fam == "logit" else sm.OLS(d[col].astype(float), X)
            fit = mod.fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.spk)[0]}) \
                if fam == "logit" else mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.spk)[0]})
            ci = fit.conf_int()
            for term in ["n_dev_neighbours", "spk_dev_rate"]:
                ctx.append({"outcome": col, "model": fam, "term": term, "coef": fit.params[term],
                            "ci_lo": ci.loc[term, 0], "ci_hi": ci.loc[term, 1], "p": fit.pvalues[term],
                            "n_words": len(d), "n_speakers": d.spk.nunique()})
    except Exception as e:  # noqa: BLE001
        rep.add("Context model", f"failed: {e}")
    if ctx:
        ctx = pd.DataFrame(ctx)
        write_table(ctx, rep.dir / "context_model")
        rep.add_table("Accent in context, canonical words only: does a correctly pronounced word fare worse "
                      "when nearby words (two either side) or the speaker's speech overall are mispronounced?",
                      ctx.round(4), note="Controls: word frequency and length. Errors: logistic regression "
                                         "(coefficients in log-odds). Audio reliance: linear regression. "
                                         "Standard errors clustered by speaker.")

    # ------------------------------------------------ per speaker: accent strength vs canonical-word outcomes
    sp = cc.groupby(["spk", "first_language"]).agg(canonical_err=("err", "mean"), n_words=("err", "size")) \
        .reset_index()
    sp["spk_dev_rate"] = sp.spk.map(spk_rate)
    if "log_audio_dep" in cc:
        sp = sp.merge(cc.groupby("spk").log_audio_dep.mean().rename("canonical_log_audio_dep").reset_index(), on="spk")
    write_table(sp, rep.dir / "speakers")
    trend = {"spearman_canonical_err_vs_spk_dev_rate": float(sp.canonical_err.corr(sp.spk_dev_rate, method="spearman"))}
    if "canonical_log_audio_dep" in sp:
        trend["spearman_canonical_audio_dep_vs_spk_dev_rate"] = float(
            sp.canonical_log_audio_dep.corr(sp.spk_dev_rate, method="spearman"))
    rep.add(f"Per-speaker trend ({len(sp)} speakers)", "; ".join(f"{k} = {v:.3f}" for k, v in trend.items()))

    # ------------------------------------------------ recording quality: P1 within thirds of the blind SNR estimate
    snr = load_stage1(cfg)[2][["utt_id", "snr_est"]].drop_duplicates("utt_id") if "snr_est" not in m else None
    mm = m.merge(snr, on="utt_id", how="left") if snr is not None else m
    if mm.snr_est.notna().any():
        mm = mm.copy()
        mm["snr_bin"] = pd.qcut(mm.snr_est.rank(method="first"), 3, labels=["low", "mid", "high"])
        st = []
        for b, d in mm[mm.cls.isin(["C", "N"])].groupby("snr_bin", observed=True):
            d = d.copy()
            d["key_code"] = pd.factorize(d.key)[0]
            pt, lo, hi, p = boot(d, lambda x: matched_diff(x, "err"), nb, cfg.seed)
            st.append({"snr_third": b, "snr_range_db": f"{d.snr_est.min():.1f} to {d.snr_est.max():.1f}",
                       "n_N": int((d.cls == "N").sum()), "n_C": int((d.cls == "C").sum()),
                       "P1": pt, "ci_lo": lo, "ci_hi": hi})
        st = pd.DataFrame(st)
        write_table(st, rep.dir / "p1_by_snr")
        rep.add_table("P1 within thirds of recording quality (blind SNR estimate, pooled over all words)", st.round(4),
                      note="If the penalty were a recording-quality effect, it would vanish in the cleanest third.")

    # ------------------------------------------------ which natives (Speech Accent Archive): fixed before the run
    if "native_checked" in ref_all and ref_all.native_checked.notna().any():
        def p1_of(r):
            mm_, _, _ = matched_positions(r)
            if mm_.empty or (mm_.cls == "N").sum() == 0:
                return None
            mm_ = mm_[mm_.cls.isin(["C", "N"])]
            pt_, lo_, hi_, _ = boot(mm_, lambda x: matched_diff(x, "err"), nb, cfg.seed)
            return {"n_native_speakers": int(mm_.loc[mm_.cls == "N", "spk"].nunique()),
                    "n_N": int((mm_.cls == "N").sum()), "n_C": int((mm_.cls == "C").sum()),
                    "err_N": float(mm_.loc[mm_.cls == "N", "err"].mean()), "P1": pt_, "ci_lo": lo_, "ci_hi": hi_}
        lab_nat = ref_all.native_checked.notna()
        us = ref_all.get("dialect_region", pd.Series("", index=ref_all.index)).astype(str).str.strip().str.lower()
        variants = [("main: natives with a phonetic transcription", ref),
                    ("plus natives without a transcription", ref_all),
                    ("US-born natives only (with a transcription)", ref[~lab_nat.loc[ref.index] | us.loc[ref.index].eq("usa")])]
        vt = [{"natives": name, **r} for name, d in variants if (r := p1_of(d)) is not None]
        # do untranscribed natives make more errors? (they cannot be checked for skipped words)
        cmp_ = ref_all[lab_nat].copy()
        cmp_["cls"] = np.where(cmp_.native_checked.eq(False), "U", "N")
        cm, _, _ = matched_positions(cmp_.assign(cls=np.where(cmp_.cls == "U", "C", "N")))
        if (cm.cls == "C").sum() and (cm.cls == "N").sum():
            pt, lo, hi, _ = boot(cm, lambda x: matched_diff(x, "err"), nb, cfg.seed)
            rep.add("Untranscribed minus transcribed natives (error rate, matched positions)",
                    f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]. Skipped or misread words count as errors for untranscribed "
                    "natives only, so a positive difference is expected and makes the second row conservative.")
        if vt:
            vt = pd.DataFrame(vt)
            write_table(vt, rep.dir / "p1_by_native_set")
            rep.add_table("P1 by choice of native speakers (main row fixed in advance; the others are robustness checks)",
                          vt.round(4))

    # ------------------------------------------------ accent the phoneme labels miss (Speech Accent Archive)
    if "narrow_excess" in m and m.loc[m.cls == "C", "narrow_excess"].notna().sum() > 200:
        cn = m[(m.cls == "C") & m.narrow_excess.notna()].copy()
        cn["q"] = pd.qcut(cn.narrow_excess.rank(method="first"), 4, labels=["Q1 most native-like", "Q2", "Q3",
                                                                            "Q4 least native-like"])
        nat = m[m.cls == "N"]
        qq = []
        for q, d in cn.groupby("q", observed=True):
            dd = pd.concat([d, nat])
            dd["key_code"] = pd.factorize(dd.key)[0]
            pt, lo, hi, p = boot(dd, lambda x: matched_diff(x, "err"), nb, cfg.seed)
            qq.append({"narrow_excess_quarter": q, "n_C": len(d), "excess_mean": d.narrow_excess.mean(),
                       "err_C": d.err.mean(), "P1": pt, "ci_lo": lo, "ci_hi": hi})
        qq = pd.DataFrame(qq)
        write_table(qq, rep.dir / "p1_by_narrow_excess")
        rep.add_table("Canonical words by how accented their narrow transcription is (quarters of narrow_excess)",
                      qq.round(4),
                      note="All these words have native phonemes. narrow_excess = distance of the word's full narrow "
                           "transcription (aspiration, length, nasalization, vowel detail) from native readings of the "
                           "same word, minus the natives' own spread. If P1 rises across quarters, the penalty "
                           "tracks accent that phoneme-level labels do not show.")
        try:
            import statsmodels.api as sm
            from wordfreq import zipf_frequency
            cn["word_freq"] = [zipf_frequency(w or "", "en") for w in cn.ref_word]
            X = sm.add_constant(cn[["narrow_excess", "word_freq"]].astype(float))
            fit = sm.Logit(cn.err.astype(float), X).fit(disp=0, cov_type="cluster",
                                                         cov_kwds={"groups": pd.factorize(cn.spk)[0]})
            ci = fit.conf_int().loc["narrow_excess"]
            rep.add("Narrow-transcription accent and errors on canonical words",
                    f"Logistic regression of error on narrow_excess (controlling word frequency, clustered by speaker): "
                    f"coefficient {fit.params['narrow_excess']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] log-odds per unit, "
                    f"p = {fit.pvalues['narrow_excess']:.3g}, {len(cn)} words, {cn.spk.nunique()} speakers.")
        except Exception as e:  # noqa: BLE001
            rep.add("Narrow-transcription accent and errors on canonical words", f"model failed: {e}")

    # ------------------------------------------------ verdict, stated plainly
    def row(tag):
        r = res[(res.id == tag) & (res.contrast == "C - N")]
        return None if r.empty or "estimate" not in r or pd.isna(r.estimate.iloc[0]) else r.iloc[0]
    p1 = row("P1")
    verdict = []
    if p1 is not None:
        v = lono[lono.id == "P1"].estimate_C_minus_this_native.dropna() if len(lono) else pd.Series(dtype=float)
        # few native speakers: every one must agree; many (Speech Accent Archive): at least 90% must
        same_sign = len(v) and ((v > 0).all() if len(v) <= 12 else (v > 0).mean() >= 0.9)
        if p1.ci_lo > 0 and same_sign:
            verdict.append("P1 supports an accent penalty: correctly pronounced non-native words are wrong more "
                           "often than native readings of the same words, against every native speaker (with more "
                           "than 12 native speakers: against at least 90% of them).")
        elif p1.ci_lo > 0:
            verdict.append("P1 is positive overall but not against every native speaker; treat as weak.")
        else:
            verdict.append("P1 does not show an accent penalty beyond mispronunciation.")
    for tag, good, text in (("P2", 1, "more prior completion"), ("P3", -1, "less use of the audio")):
        r = row(tag)
        if r is None:
            continue
        sig = (r.ci_lo > 0) if good > 0 else (r.ci_hi < 0)
        verdict.append(f"{tag}: {'supports' if sig else 'does not support'} {text} for correctly pronounced "
                       f"non-native words.")
    dc = res[(res.id == "P1") & (res.contrast == "D - C (check)")]
    if len(dc) and not pd.isna(dc.estimate.iloc[0]):
        rep.check("annotation check: deviant words err more than canonical words", dc.ci_lo.iloc[0] > 0,
                  f"D - C error rate = {dc.estimate.iloc[0]:.4f} [{dc.ci_lo.iloc[0]:.4f}, {dc.ci_hi.iloc[0]:.4f}]",
                  kind="info", blocking=False)
    rep.add("Verdict", " ".join(verdict) if verdict else "No verdict (missing outcomes).")
    rep.add("Caveats", "Canonical means no mispronounced phone was marked; vowel quality within a phoneme, "
                       "rhythm and intonation were not annotated, so a canonical word can still sound accented. "
                       "Native words are assumed canonical. There are 4 native speakers, which is why each is "
                       "also used alone above.")
    write_json({"trend": trend, "verdict": verdict, "split": args.split,
                "primary": res[res.contrast == "C - N"].to_dict("records")}, rep.dir / "summary.json")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
