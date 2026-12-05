#!/usr/bin/env python
"""Stage 7 (exploratory, outside the plan's primary outcomes): analyses that probe the
same question from other angles, or that become the main route if a gate fails.

Every number here is EXPLORATORY. By default it is computed with speaker-grouped
cross-validation on development speakers only (explore.eval = dev_cv), so confirmation
speakers stay untouched (ground rule 3). Set explore.eval = confirmation to fit on all
development speakers and score confirmation speakers instead (do this once, at the end).

Analyses (--analyses, default all):
  scores            out-of-fold word scores for B-out, probe, probe+B-out at the chosen layer
  error_types       AUROC separately for substitutions and insertions, per group
  confident_errors  errors the model was confident about: how many, and can the probe find them
  conditional       AUROC within bins of equal output confidence (information beyond B-out)
  budgets           error-catch and false-flag rates per group across flagging budgets
  calibration       calibration intercept/slope and ECE per group (raw confidence and probes)
  speakers          per-speaker error rate vs per-speaker AUROC
  layer_profile     AUROC of probe and probe+B-out at every stored layer, per group
  logit_lens        when the decoder commits to a word, and whether the reference word was
                    preferred at an earlier layer before being overridden ("found then lost")
  mlp               a small nonlinear probe vs the linear probe (is the signal linear?)
  deletions         can the state after word i predict that a reference word is missing next?

Stage 7b (--report-stage 7b; default analyses = the two controls below):
  lexical           is the probe's gain just word identity? Adds output+word-identity baseline (B-lexout), an
                    embedding-layer probe, AUROC among occurrences of the same word, and words never seen in training
  wer_matched       is the group gap an accuracy effect? WER bands, speaker trends, utterance-WER matching, and
                    the noise/rotation split repeated for low-WER and high-WER speakers

Usage: python scripts/stage_7_explore.py --config CFG [--analyses a b ...]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aes.align.normalize import split_reference  # noqa: E402
from aes.config import load_config  # noqa: E402
from aes.data.groups import assign_groups  # noqa: E402
from aes.data.manifest import load_manifests  # noqa: E402
from aes.decode.driver import load_stage1  # noqa: E402
from aes.io import hash_unit, read_json, write_json, write_parquet, write_table  # noqa: E402
from aes.probes.data import attach_hidden, load_analysis, stored_layers  # noqa: E402
from aes.probes.features import B_OUT  # noqa: E402
from aes.probes.logreg import class_balanced_weights, fit_logreg, get_device  # noqa: E402
from aes.probes.protocol import ProbeTrainer, inner_split, speaker_folds  # noqa: E402
from aes.runlog import Report, seed_everything  # noqa: E402
from aes.stats.bootstrap import bootstrap_ci  # noqa: E402
from aes.stats.metrics import auroc, auroc_within_type, calibration, platt_apply, platt_fit  # noqa: E402

ALL = ["scores", "error_types", "confident_errors", "conditional", "budgets", "calibration", "speakers",
       "layer_profile", "logit_lens", "mlp", "deletions"]
CONTROLS = ["lexical", "wer_matched"]   # Stage 7b (--report-stage 7b)
SCORES = ["B-out", "probe", "probe+B-out"]
NEEDS_SCORES = {"error_types", "confident_errors", "conditional", "budgets", "calibration", "speakers", "wer_matched",
                "lexical"}


# ============================================================================ helpers
def savefig(fig, path_no_ext):
    fig.tight_layout()
    fig.savefig(str(path_no_ext) + ".png", dpi=150)
    fig.savefig(str(path_no_ext) + ".pdf")
    plt.close(fig)


def ci(fn, spk, nb, seed):
    pt, lo, hi, _ = bootstrap_ci(fn, spk, nb, seed)
    return pt, lo, hi


def ci_strat(fn, spk, strata, nb, seed):
    """Speaker bootstrap that resamples speakers within each stratum (e.g. group), so every
    resample keeps both groups even when one group has only two speakers."""
    pt, lo, hi, _ = bootstrap_ci(fn, spk, nb, seed, strata=strata)
    return pt, lo, hi


def group_sets(E: pd.DataFrame, schemes: list[str]):
    """(scheme, group, mask): pooled first, then each group of each scheme."""
    yield "all", "pooled", np.ones(len(E), bool)
    for sc in schemes:
        col = "group" if sc == "primary" else f"group__{sc}"
        if col not in E:
            continue
        for g in sorted(E[col].dropna().astype(str).unique()):
            yield sc, g, (E[col].astype(str) == g).to_numpy()


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    if len(y) == 0:
        return float("nan")
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() * abs(y[m].mean() - p[m].mean())
    return float(tot / len(y))


class Ctx:
    """Shared state: config, data frames, chosen layer, report."""

    def __init__(self, cfg, rep, args):
        self.cfg, self.rep = cfg, rep
        self.ex = cfg.explore
        self.nb = int(self.ex["n_boot"])
        self.seed = cfg.seed
        self.trainer = ProbeTrainer(cfg)
        self.gb = bool(cfg.probes["group_balanced_main_fit"])
        self.mode = self.ex["eval"]
        self.out = cfg.paths.outputs / "explore" / cfg.model_tag / cfg.corpus_set / cfg.run_name
        self.out.mkdir(parents=True, exist_ok=True)
        self.pdir = cfg.paths.probes / cfg.model_tag / cfg.corpus_set
        self.schemes = ["primary"] + list(self.ex.get("extra_schemes") or [])
        self.summary: dict = {"eval": self.mode}
        self._load()

    def _load(self):
        cfg = self.cfg
        df = load_analysis(cfg)
        df = df[df.split.isin(["development", "confirmation"])].reset_index(drop=True)
        extra = [s for s in self.schemes if s != "primary"]
        if extra:
            man = load_manifests(cfg.paths, cfg.corpora)
            for sc in extra:
                try:
                    man[f"group__{sc}"] = assign_groups(man, sc)
                except ValueError as e:
                    self.rep.add(f"Scheme {sc}", f"skipped: {e}")
                    continue
                df = df.merge(man[["utt_id", f"group__{sc}"]], on="utt_id", how="left")
        self.df = df
        sel_p = self.pdir / "selection.json"
        layers = stored_layers(cfg, "fixed")
        if sel_p.exists():
            sel = read_json(sel_p)
            self.layer, self.state = int(sel["layer"]), str(sel["state"])
            self.rep.add("Layer", f"Chosen in Stage 3: layer {self.layer}, state {self.state} "
                         f"(G1 pass: {sel.get('g1_pass')}).")
        else:
            st = "pre" if "pre" in layers else sorted(layers)[0]
            ls = layers[st]
            self.layer, self.state = ls[int(round(0.75 * (len(ls) - 1)))], st
            self.rep.deviation(f"No Stage 3 selection.json; using layer {self.layer} ({st}) at ~75% depth.")
        self.layers_avail = layers
        self.summary.update({"layer": self.layer, "state": self.state})
        l2p = self.out / f"scores_{self.mode}_l2.json"
        self.l2 = read_json(l2p) if l2p.exists() else {}

    # -------------------------------------------------- dev / eval split
    def split(self, frame: pd.DataFrame, H: np.ndarray | None):
        dm = (frame.split == "development").to_numpy()
        dev = frame[dm].reset_index(drop=True)
        Hd = None if H is None else H[dm]
        if self.mode == "confirmation":
            conf = frame[~dm].reset_index(drop=True)
            Hc = None if H is None else H[~dm]
            return dev, Hd, conf, Hc
        return dev, Hd, None, None

    def score(self, fs: str, dev, Hd, conf, Hc, l2=None):
        """Returns (dev OOF scores, eval scores, l2). Eval = dev OOF in dev_cv mode."""
        need_h = fs.startswith("probe")
        if l2 is None:
            l2 = self.trainer.fit(dev, fs, Hd if need_h else None, group_balanced=self.gb).l2
        oof = self.trainer.oof_scores(dev, fs, Hd if need_h else None, l2, group_balanced=self.gb,
                                      k=int(self.ex["n_folds"]))
        if self.mode == "confirmation":
            _, s = self.trainer.fit_score(dev, conf, fs, Hd if need_h else None, Hc if need_h else None,
                                          group_balanced=self.gb, l2=l2, what=f"explore {fs}")
            return oof, s, l2
        return oof, oof, l2


# ============================================================================ analyses
def an_scores(c: Ctx):
    f = c.out / f"scores_{c.mode}.parquet"
    if f.exists():
        c.E = pd.read_parquet(f)
        c.l2 = read_json(c.out / f"scores_{c.mode}_l2.json")
        c.rep.add("Scores", f"loaded cached `{f.name}` ({len(c.E)} words). Delete it to recompute.")
        return
    dfm, H = attach_hidden(c.cfg, c.df, c.layer, c.state)
    dev, Hd, conf, Hc = c.split(dfm, H)
    keep = ["utt_id", "word_idx", "corpus", "spk", "split", "group", "sentence_id", "y", "error_type", "word_norm",
            "conf_min", "word_freq", "is_name"] + [x for x in dfm.columns if x.startswith("group__")]
    E = (conf if c.mode == "confirmation" else dev)[keep].copy()
    D = dev[keep].copy()
    c.l2 = {}
    for fs in SCORES:
        oof, s, l2 = c.score(fs, dev, Hd, conf, Hc)
        E[f"s_{fs}"], D[f"oof_{fs}"] = s, oof
        c.l2[fs] = l2
        print(f"[7] scores {fs}: AUROC={auroc(E.y.to_numpy(), s):.4f} l2={l2}", flush=True)
    # Platt per score, fitted on pooled development OOF scores (2 parameters)
    for fs in SCORES:
        ok = ~np.isnan(D[f"oof_{fs}"].to_numpy())
        a, b = platt_fit(D[f"oof_{fs}"].to_numpy()[ok], D.y.to_numpy()[ok])
        E[f"p_{fs}"] = platt_apply(E[f"s_{fs}"].to_numpy(), (a, b))
    E["p_raw"] = 1.0 - E["conf_min"].astype(float)  # the model's own confidence, no fitting
    E["s_raw"] = E["p_raw"]
    write_parquet(E, f)
    write_json(c.l2, c.out / f"scores_{c.mode}_l2.json")
    c.E = E


def an_error_types(c: Ctx):
    E, rows = c.E, []
    y, spk = E.y.to_numpy(), E.spk.to_numpy()
    for sc, g, m in group_sets(E, c.schemes):
        for et in ("sub", "ins"):
            mm = m & ((y == 0) | (E.error_type == et).to_numpy())
            n_err = int((mm & (y == 1)).sum())
            for fs in ["raw"] + SCORES:
                s = E[f"s_{fs}"].to_numpy()
                if n_err < 5:
                    pt = lo = hi = float("nan")
                else:
                    yy, ss, sp = y[mm], s[mm], spk[mm]
                    pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
                rows.append({"scheme": sc, "group": g, "error_type": et, "score": fs, "auroc": pt, "ci_lo": lo,
                             "ci_hi": hi, "n_errors": n_err, "n_speakers": int(len(np.unique(spk[m])))})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "error_types")
    c.rep.add_table("Error types: AUROC for substitutions vs correct and insertions vs correct", T.round(4),
                    note="`raw` is 1 - conf_min with no fitting. Groups with < 5 errors of a type are left empty.")
    counts = E.groupby(["group", "error_type"]).size().unstack(fill_value=0).reset_index()
    c.rep.add_table("Word counts by group and error type (evaluation words)", counts)


def an_confident_errors(c: Ctx):
    E, rows = c.E, []
    y, spk = E.y.to_numpy(), E.spk.to_numpy()
    cm = E.conf_min.to_numpy()
    for tau in c.ex["conf_thresholds"]:
        hi_c = cm >= tau
        thr = {fs: np.quantile(E[f"s_{fs}"], 0.9) for fs in SCORES}  # pooled 10% budget
        for sc, g, m in group_sets(E, c.schemes):
            err = m & (y == 1)
            if err.sum() == 0:
                continue
            sp_e, conf_e = spk[err], hi_c[err].astype(float)
            pt, lo, hi = ci(lambda ix: conf_e[ix].mean(), sp_e, c.nb, c.seed)
            base = {"tau": tau, "scheme": sc, "group": g, "n_errors": int(err.sum()),
                    "n_confident_errors": int((err & hi_c).sum())}
            rows.append({**base, "metric": "share_of_errors_confident", "score": "-", "value": pt, "ci_lo": lo,
                         "ci_hi": hi})
            sl = m & hi_c
            if (sl & (y == 1)).sum() >= 5 and (sl & (y == 0)).sum() >= 5:
                for fs in SCORES:
                    s = E[f"s_{fs}"].to_numpy()
                    yy, ss, sp = y[sl], s[sl], spk[sl]
                    pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
                    rows.append({**base, "metric": "auroc_within_confident_words", "score": fs, "value": pt,
                                 "ci_lo": lo, "ci_hi": hi})
                    caught = (s[err & hi_c] >= thr[fs]).astype(float)
                    sp_c = spk[err & hi_c]
                    pt, lo, hi = ci(lambda ix: caught[ix].mean(), sp_c, c.nb, c.seed)
                    rows.append({**base, "metric": "confident_errors_caught_at_10pct", "score": fs, "value": pt,
                                 "ci_lo": lo, "ci_hi": hi})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "confident_errors")
    c.rep.add_table("Confident errors (conf_min >= tau): how many, and does the hidden state find them?", T.round(4),
                    note="If the probe's AUROC within confident words is well above B-out's, the hidden state "
                         "carries error information the output distribution hides. This is the sharpest form of "
                         "the RQ1 claim and survives even when the pooled G1 gain is small.")
    p = T[(T.metric == "auroc_within_confident_words") & (T.scheme == "all")]
    c.summary["confident_auroc_pooled"] = {f"{r.tau}:{r.score}": r.value for r in p.itertuples()}


def an_conditional(c: Ctx):
    E, rows = c.E, []
    y, spk = E.y.to_numpy(), E.spk.to_numpy()
    sb = E["s_B-out"].to_numpy()
    bins = np.clip(np.searchsorted(np.quantile(sb, np.linspace(0, 1, 11))[1:-1], sb, side="right"), 0, 9)
    for sc, g, m in group_sets(E, c.schemes):
        for fs in ["probe", "probe+B-out", "B-out"]:
            s = E[f"s_{fs}"].to_numpy()
            yy, ss, sp, bb = y[m], s[m], spk[m], bins[m]
            if yy.sum() < 5:
                continue
            pt, lo, hi = ci(lambda ix: auroc_within_type(yy[ix], ss[ix], bb[ix]), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "score": fs, "auroc_within_bout_decile": pt, "ci_lo": lo,
                         "ci_hi": hi, "n_errors": int(yy.sum()), "n_speakers": int(len(np.unique(sp)))})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "conditional_auroc")
    c.rep.add_table("AUROC among words with the same output confidence (within B-out deciles)", T.round(4),
                    note="Words are binned into ten bins of equal B-out score; AUROC is computed inside each bin and "
                         "averaged. B-out itself should be near 0.5 here. A probe well above 0.5 ranks errors that "
                         "the output distribution cannot tell apart; differences between groups show whose errors "
                         "are hidden from the output confidence.")
    p = T[(T.scheme == "all") & (T.score == "probe")]
    if len(p):
        c.summary["conditional_auroc_probe_pooled"] = float(p.auroc_within_bout_decile.iloc[0])


def an_budgets(c: Ctx):
    E, rows = c.E, []
    y = E.y.to_numpy()
    for fs in ["raw"] + SCORES:
        s = E[f"s_{fs}"].to_numpy()
        for b in c.ex["budgets"]:
            thr = np.quantile(s, 1 - b)
            f = s >= thr
            for sc, g, m in group_sets(E, c.schemes):
                e, k = m & (y == 1), m & (y == 0)
                rows.append({"score": fs, "budget": b, "scheme": sc, "group": g,
                             "error_catch": f[e].mean() if e.any() else np.nan,
                             "correct_flagged": f[k].mean() if k.any() else np.nan, "flag_rate": f[m].mean(),
                             "n_errors": int(e.sum()), "n_words": int(m.sum())})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "budget_curves")
    c.rep.add_table("Error-catch rate per group at pooled flagging budgets", T[T.budget.isin([0.05, 0.1, 0.2])].round(4),
                    note="The threshold flags the least-confident b share of ALL evaluation words; each group's share "
                         "of its own errors caught is then compared. Full table in budget_curves.csv.")
    prim = T[T.scheme == "primary"]
    if len(prim):
        fig, axes = plt.subplots(1, len(["raw"] + SCORES), figsize=(3.2 * 4, 3.2), sharey=True)
        for ax, fs in zip(axes, ["raw"] + SCORES):
            for g, gg in prim[prim.score == fs].groupby("group"):
                ax.plot(gg.budget, gg.error_catch, marker="o", label=g)
            ax.set_title(fs)
            ax.set_xlabel("flag budget (share of all words)")
        axes[0].set_ylabel("share of group's errors flagged")
        axes[-1].legend(fontsize=7)
        savefig(fig, c.rep.dir / "budget_curves")


def an_calibration(c: Ctx):
    E, rows = c.E, []
    y, spk = E.y.to_numpy(), E.spk.to_numpy()
    for fs in ["raw"] + SCORES:
        p = E[f"p_{fs}"].to_numpy()
        for sc, g, m in group_sets(E, c.schemes):
            yy, pp, sp = y[m].astype(float), p[m], spk[m]
            if yy.sum() < 5:
                continue
            sl, ic = calibration(yy, pp)
            _, lo, hi = ci(lambda ix: calibration(yy[ix], pp[ix])[1], sp, c.nb, c.seed)
            rows.append({"score": fs, "scheme": sc, "group": g, "cal_intercept": ic, "ci_lo": lo, "ci_hi": hi,
                         "cal_slope": sl, "ece": ece(yy, pp), "mean_pred_p_wrong": pp.mean(),
                         "observed_error_rate": yy.mean(), "n_words": int(m.sum()), "n_errors": int(yy.sum())})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "calibration")
    c.rep.add_table("Calibration per group", T.round(4),
                    note="`raw` = 1 - conf_min used directly as P(wrong). Other scores are Platt-scaled on pooled "
                         "development out-of-fold scores. A positive intercept means the group's errors are more "
                         "frequent than the score says (overconfidence for that group).")
    prim = T[(T.scheme == "primary")]
    if len(prim):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, fs in zip(axes, ["raw", "probe+B-out"]):
            for g in sorted(E.group.dropna().astype(str).unique()):
                m = (E.group.astype(str) == g).to_numpy()
                pp, yy = E[f"p_{fs}"].to_numpy()[m], y[m]
                if len(pp) < 50:
                    continue
                q = np.quantile(pp, np.linspace(0, 1, 11))
                idx = np.clip(np.searchsorted(q[1:-1], pp, side="right"), 0, 9)
                xs = [pp[idx == b].mean() for b in range(10) if (idx == b).any()]
                ys = [yy[idx == b].mean() for b in range(10) if (idx == b).any()]
                ax.plot(xs, ys, marker="o", label=g)
            ax.plot([0, 1], [0, 1], "k--", lw=0.7)
            ax.set_xscale("symlog", linthresh=0.01)
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set_title(f"reliability: {fs}")
            ax.set_xlabel("predicted P(wrong)")
            ax.set_ylabel("observed error rate")
            ax.legend(fontsize=7)
        savefig(fig, c.rep.dir / "reliability")


def an_speakers(c: Ctx):
    E = c.E
    _, _, utts, _ = load_stage1(c.cfg)
    man = load_manifests(c.cfg.paths, c.cfg.corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    utts = utts.merge(man[["utt_id", "spk"]], on="utt_id")
    w = utts.groupby("spk").agg(ref_words=("n_ref_words", "sum"), subs=("subs", "sum"), dels=("dels", "sum"),
                                ins=("ins", "sum")).reset_index()
    w["wer"] = (w.subs + w.dels + w.ins) / w.ref_words.clip(lower=1)
    rows = []
    for s, g in E.groupby("spk"):
        r = {"spk": s, "group": g.group.iloc[0], "n_words": len(g), "n_errors": int(g.y.sum())}
        for fs in ["raw"] + SCORES:
            r[f"auroc_{fs}"] = auroc(g.y.to_numpy(), g[f"s_{fs}"].to_numpy()) if g.y.sum() >= 5 else np.nan
        r["cal_intercept_probe+B-out"] = calibration(g.y.to_numpy().astype(float), g["p_probe+B-out"].to_numpy())[1] \
            if 0 < g.y.sum() < len(g) else np.nan
        rows.append(r)
    S = pd.DataFrame(rows).merge(w[["spk", "wer"]], on="spk", how="left")
    S["gain_probe+B-out_minus_B-out"] = S["auroc_probe+B-out"] - S["auroc_B-out"]
    write_table(S, c.rep.dir / "speakers")
    corr = []
    for col in ["auroc_B-out", "auroc_probe+B-out", "gain_probe+B-out_minus_B-out", "cal_intercept_probe+B-out"]:
        d = S.dropna(subset=[col, "wer"])
        if len(d) >= 5:
            rho = spearmanr(d.wer, d[col]).statistic
            corr.append({"x": "speaker WER", "y": col, "spearman_rho": rho, "n_speakers": len(d)})
    C = pd.DataFrame(corr)
    write_table(C, c.rep.dir / "speakers_correlations")
    c.rep.add_table("Speaker level: correlation of speaker WER with probe quality", C.round(4),
                    note="If AUROC or the probe's gain falls as WER rises, the group gap in Stage 4 (noise N) may be "
                         "an accuracy effect rather than a group effect (a risk named in the plan).")
    c.rep.add_table("Per-speaker table", S.round(4), max_rows=60)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for g, gg in S.groupby("group"):
        ax.scatter(gg.wer, gg["auroc_probe+B-out"], label=str(g), s=18)
    ax.set_xlabel("speaker WER")
    ax.set_ylabel("speaker AUROC (probe+B-out)")
    ax.legend(fontsize=7)
    savefig(fig, c.rep.dir / "speakers_wer_vs_auroc")


def an_layer_profile(c: Ctx):
    rows = []
    l2 = getattr(c, "l2", None) or {}
    for state, ls in c.layers_avail.items():
        for layer in ls:
            dfm, H = attach_hidden(c.cfg, c.df, layer, state)
            dev, Hd, _, _ = c.split(dfm, H)  # always development CV: this is a profile, not a final number
            y, spk = dev.y.to_numpy(), dev.spk.to_numpy()
            sc_ = {}
            for fs in ["probe", "probe+B-out"]:
                sc_[fs] = c.trainer.oof_scores(dev, fs, Hd, l2.get(fs, 1e-2), group_balanced=c.gb,
                                               k=int(c.ex["n_folds"]))
            if "B-out" not in sc_ and not hasattr(c, "_bout_dev"):
                c._bout_dev = (dev[["utt_id", "word_idx"]].copy(),
                               c.trainer.oof_scores(dev, "B-out", None, l2.get("B-out", 1e-2), group_balanced=c.gb,
                                                    k=int(c.ex["n_folds"])))
            key, sb = c._bout_dev
            sb = dev[["utt_id", "word_idx"]].merge(key.assign(_s=sb), on=["utt_id", "word_idx"], how="left")._s.to_numpy()
            for sc, g, m in group_sets(dev, c.schemes):
                if y[m].sum() < 5:
                    continue
                for fs, s in sc_.items():
                    rows.append({"layer": layer, "state": state, "scheme": sc, "group": g, "score": fs,
                                 "auroc": auroc(y[m], s[m]), "n_errors": int(y[m].sum())})
                rows.append({"layer": layer, "state": state, "scheme": sc, "group": g, "score": "gain_vs_B-out",
                             "auroc": auroc(y[m], sc_["probe+B-out"][m]) - auroc(y[m], sb[m]),
                             "n_errors": int(y[m].sum())})
            print(f"[7] layer_profile L{layer} {state}: pooled probe AUROC={auroc(y, sc_['probe']):.4f}", flush=True)
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "layer_profile")
    piv = T[(T.scheme != "all") | (T.group == "pooled")]
    c.rep.add_table("Layer profile (development CV; point estimates)", piv.round(4), max_rows=120,
                    note="Where in depth does the error signal appear, and does it appear at the same depth for every "
                         "group? `gain_vs_B-out` is AUROC(probe+B-out) - AUROC(B-out).")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, fs in zip(axes, ["probe", "gain_vs_B-out"]):
        for (st, g), gg in T[(T.score == fs) & (T.scheme.isin(["all", "primary"]))].groupby(["state", "group"]):
            gg = gg.sort_values("layer")
            ax.plot(gg.layer, gg.auroc, marker=".", label=f"{st}:{g}")
        ax.set_xlabel("decoder hidden-state index")
        ax.set_title(fs)
        ax.legend(fontsize=6)
    savefig(fig, c.rep.dir / "layer_profile")


def an_logit_lens(c: Ctx):
    import torch
    import torch.nn.functional as F
    if c.cfg.family != "whisper":
        c.rep.add("Logit lens", "Whisper only; skipped.")
        return
    tier = "fixed"
    n_dec = None
    from aes.decode.driver import make_runner
    runner = make_runner(c.cfg)
    n_dec = runner.n_dec
    if sorted(c.layers_avail.get("pre", [])) != list(range(n_dec + 1)):
        tier = "sweep"
        c.rep.deviation("Logit lens uses the sweep subset (all layers stored only there).")
    layers = list(range(n_dec + 1))
    dev = c.df[c.df.split == "development"].reset_index(drop=True)
    idx0, _ = attach_hidden(c.cfg, dev, layers[-1], "pre", tier)
    W = idx0
    cap = int(c.ex["lens_max_words"])
    if len(W) > cap:
        keep = np.argsort([hash_unit("lens", c.seed, u, w) for u, w in zip(W.utt_id, W.word_idx)])[:cap]
        W = W.iloc[np.sort(keep)].reset_index(drop=True)
    # token ids: produced first sub-token, and the reference word's first sub-token for substitutions
    _, _, utts, _ = load_stage1(c.cfg)
    tok_of = dict(zip(utts.utt_id, utts.tokens))
    man = load_manifests(c.cfg.paths, c.cfg.corpora).set_index("utt_id")
    prod, ref, first = [], [], []
    rawcache = {}
    for r in W.itertuples():
        S = tok_of[r.utt_id]
        pt = int(S[int(r.tok_start)])
        prod.append(pt)
        first.append(int(r.tok_start) == runner.n_prefix)
        rt = -1
        if r.error_type == "sub" and int(r.ref_idx) >= 0:
            if r.utt_id not in rawcache:
                rawcache[r.utt_id] = split_reference(man.loc[r.utt_id, "ref_text"], man.loc[r.utt_id, "corpus"])[1]
            rr = rawcache[r.utt_id]
            if int(r.ref_idx) < len(rr):
                rt = runner.ref_first_token(rr[int(r.ref_idx)], pt, r.word_raw)
        ref.append(rt)
    prod, ref, first = np.array(prod), np.array(ref), np.array(first)
    has_ref = (ref >= 0) & (ref != prod)
    dec = runner.model.model.decoder
    proj = runner.model.proj_out
    dev_ = runner.device
    n, L = len(W), len(layers)
    lp_prod = np.zeros((n, L), np.float32)
    lp_ref = np.full((n, L), np.nan, np.float32)
    top_prod = np.zeros((n, L), bool)
    top_ref = np.zeros((n, L), bool)
    rank_prod = np.zeros((n, L), np.int32)
    keyW = W[["utt_id", "word_idx"]]
    for li, layer in enumerate(layers):
        sub, H = attach_hidden(c.cfg, keyW.assign(corpus=W.corpus.values), layer, "pre", tier)
        assert len(sub) == n and (sub.utt_id.values == W.utt_id.values).all(), "lens row mismatch"
        for a in range(0, n, 2048):
            h = torch.from_numpy(np.asarray(H[a:a + 2048])).to(dev_, runner.dtype)
            with torch.no_grad():
                if layer < n_dec:
                    h = dec.layer_norm(h)
                lg = proj(h).float()
                if runner.suppress.numel():
                    lg[:, runner.suppress] = -math.inf
                fm = torch.from_numpy(first[a:a + 2048]).to(dev_)
                if runner.begin_suppress.numel() and fm.any():
                    rows_ = torch.nonzero(fm).squeeze(1)
                    lg[rows_[:, None], runner.begin_suppress[None, :]] = -math.inf
                lp = F.log_softmax(lg, -1)
                pt = torch.from_numpy(prod[a:a + 2048]).to(dev_)
                rt = torch.from_numpy(np.clip(ref[a:a + 2048], 0, None)).to(dev_)
                am = lp.argmax(-1)
                lpp = lp.gather(1, pt[:, None]).squeeze(1)
                lp_prod[a:a + 2048, li] = lpp.cpu().numpy()
                lp_ref[a:a + 2048, li] = lp.gather(1, rt[:, None]).squeeze(1).cpu().numpy()
                top_prod[a:a + 2048, li] = (am == pt).cpu().numpy()
                top_ref[a:a + 2048, li] = (am == rt).cpu().numpy()
                rank_prod[a:a + 2048, li] = (lp > lpp[:, None]).sum(-1).cpu().numpy()
        print(f"[7] logit lens layer {layer}/{n_dec}", flush=True)
    lp_ref[~has_ref] = np.nan
    top_ref[~has_ref] = False
    # sanity: final layer reproduces the produced token (B1 analogue)
    fin = top_prod[:, -1].mean()
    c.rep.check("logit lens final layer reproduces produced token", fin >= 0.995, f"{fin:.5f} of {n} words",
                kind="test", blocking=False)
    # commit layer: first layer from which the produced token stays top-1 through the last layer
    stays = np.flip(np.cumprod(np.flip(top_prod, 1), 1), 1).astype(bool)
    commit = np.where(stays.any(1), stays.argmax(1), L - 1)
    # "found then lost": the reference token was top-1 at some layer before the last, for substitutions
    ftl = top_ref[:, :-1].any(1) & has_ref
    ref_beats = (lp_ref[:, :-1] > lp_prod[:, :-1]) & has_ref[:, None]
    ref_beat_any = ref_beats.any(1)
    ref_best_layer = np.where(has_ref, np.nanargmax(np.where(np.isnan(lp_ref - lp_prod), -np.inf, lp_ref - lp_prod), 1), -1)
    PW = W[["utt_id", "word_idx", "spk", "group", "y", "error_type"] + [x for x in W.columns if x.startswith("group__")]].copy()
    PW["commit_layer"] = commit
    PW["commit_frac"] = commit / n_dec
    PW["found_then_lost"] = ftl
    PW["ref_beats_prod_any_layer"] = ref_beat_any
    PW["ref_best_layer"] = ref_best_layer
    PW["has_ref_token"] = has_ref
    write_parquet(PW, c.out / "logit_lens_words.parquet")
    np.savez_compressed(c.out / "logit_lens_arrays.npz", lp_prod=lp_prod, lp_ref=lp_ref, top_prod=top_prod)
    rows, prof = [], []
    for sc, g, m in group_sets(PW, c.schemes):
        for et in ("hit", "sub", "ins"):
            mm = m & (PW.error_type == et).to_numpy()
            if mm.sum() < 5:
                continue
            v, sp = commit[mm] / n_dec, PW.spk.to_numpy()[mm]
            pt, lo, hi = ci(lambda ix: v[ix].mean(), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "error_type": et, "metric": "mean_commit_depth", "value": pt,
                         "ci_lo": lo, "ci_hi": hi, "n_words": int(mm.sum())})
            for li, layer in enumerate(layers):
                prof.append({"scheme": sc, "group": g, "error_type": et, "layer": layer,
                             "mean_lp_produced": float(lp_prod[mm, li].mean()),
                             "share_top1_produced": float(top_prod[mm, li].mean()),
                             "share_ref_beats_produced": float(ref_beats[mm, li].mean()) if et == "sub" and li < L - 1
                             else np.nan})
        mm = m & has_ref
        if mm.sum() >= 5:
            sp = PW.spk.to_numpy()[mm]
            for name, arr in (("share_found_then_lost", ftl[mm].astype(float)),
                              ("share_ref_beats_produced_at_some_layer", ref_beat_any[mm].astype(float))):
                pt, lo, hi = ci(lambda ix: arr[ix].mean(), sp, c.nb, c.seed)
                rows.append({"scheme": sc, "group": g, "error_type": "sub", "metric": name, "value": pt, "ci_lo": lo,
                             "ci_hi": hi, "n_words": int(mm.sum())})
    T, P = pd.DataFrame(rows), pd.DataFrame(prof)
    write_table(T, c.rep.dir / "logit_lens_summary")
    write_table(P, c.rep.dir / "logit_lens_profile")
    c.rep.add_table("Logit lens: commit depth and 'found then lost' substitutions", T.round(4),
                    note="Commit depth = first layer (as a fraction of depth) from which the produced token stays the "
                         "top prediction. 'Found then lost' = for a substitution, the reference word's first token was "
                         "the top prediction at some earlier layer, and later layers replaced it. Higher shares in one "
                         "group would mean the model had the right word for that group and overrode it.")
    c.summary["lens_found_then_lost"] = {r.group: r.value for r in T[T.metric == "share_found_then_lost"].itertuples()}
    pp = P[(P.scheme.isin(["all", "primary"]))]
    if len(pp):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for (g, et), gg in pp.groupby(["group", "error_type"]):
            axes[0].plot(gg.layer, gg.share_top1_produced, marker=".", label=f"{g}:{et}")
            if et == "sub":
                axes[1].plot(gg.layer, gg.share_ref_beats_produced, marker=".", label=g)
        axes[0].set_title("share of words whose produced token is top-1")
        axes[1].set_title("substitutions: reference token beats produced token")
        for ax in axes:
            ax.set_xlabel("decoder layer")
            ax.legend(fontsize=6)
        savefig(fig, c.rep.dir / "logit_lens")
    del runner


def _mlp_oof(c: Ctx, X: np.ndarray, y: np.ndarray, spk: np.ndarray, folds: np.ndarray, seed: int) -> np.ndarray:
    import torch
    import torch.nn as nn
    dev_ = get_device()
    out = np.full(len(y), np.nan)
    hid, epochs = int(c.ex["mlp_hidden"]), int(c.ex["mlp_epochs"])
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        val = np.zeros(len(y), bool)
        val[np.flatnonzero(tr)] = inner_split(spk[tr], seed + int(f))
        fit = tr & ~val
        mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-6
        Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev_)
        yt = torch.tensor(y, dtype=torch.float32, device=dev_)
        w = torch.tensor(class_balanced_weights(y[fit]), dtype=torch.float32, device=dev_)
        torch.manual_seed(seed + int(f))
        net = nn.Sequential(nn.Linear(X.shape[1], hid), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hid, 1)).to(dev_)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        fi, vi = np.flatnonzero(fit), np.flatnonzero(val)
        best, best_state, bad = -1.0, None, 0
        for ep in range(epochs):
            net.train()
            perm = np.random.default_rng(seed + ep).permutation(len(fi))
            for a in range(0, len(fi), 4096):
                b = torch.tensor(fi[perm[a:a + 4096]], device=dev_)
                loss = (w[perm[a:a + 4096]] * nn.functional.binary_cross_entropy_with_logits(
                    net(Xt[b]).squeeze(1), yt[b], reduction="none")).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                sv = net(Xt[torch.tensor(vi, device=dev_)]).squeeze(1).cpu().numpy()
            a_ = auroc(y[vi], sv)
            if a_ > best + 1e-4:
                best, bad = a_, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 3:
                    break
        if best_state is not None:  # None if the validation speakers had a single class
            net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            out[te] = net(Xt[torch.tensor(np.flatnonzero(te), device=dev_)]).squeeze(1).cpu().numpy()
    return out


def an_mlp(c: Ctx):
    dfm, H = attach_hidden(c.cfg, c.df, c.layer, c.state)
    dev = dfm[dfm.split == "development"].reset_index(drop=True)
    Hd = H[(dfm.split == "development").to_numpy()]
    y, spk = dev.y.to_numpy(), dev.spk.to_numpy()
    k = min(int(c.ex["n_folds"]), len(np.unique(spk)))
    folds = speaker_folds(spk, k, c.seed)
    l2 = getattr(c, "l2", {}) or {}
    rows = []
    for name, use_bout in (("probe", False), ("probe+B-out", True)):
        X = np.asarray(Hd, np.float32)
        if use_bout:
            X = np.concatenate([X, np.nan_to_num(dev[B_OUT].astype(float).to_numpy(np.float32))], 1)
        s_mlp = _mlp_oof(c, X, y, spk, folds, c.seed)
        s_lin = c.trainer.oof_scores(dev, name, Hd, l2.get(name, 1e-2), group_balanced=c.gb, k=k)
        for sc, g, m in group_sets(dev, c.schemes):
            if y[m].sum() < 5:
                continue
            yy, a, b, sp = y[m], s_mlp[m], s_lin[m], spk[m]
            pa = auroc(yy, a)
            pb = auroc(yy, b)
            d, lo, hi = ci(lambda ix: auroc(yy[ix], a[ix]) - auroc(yy[ix], b[ix]), sp, c.nb, c.seed)
            rows.append({"features": name, "scheme": sc, "group": g, "auroc_mlp": pa, "auroc_linear": pb,
                         "mlp_minus_linear": d, "ci_lo": lo, "ci_hi": hi, "n_errors": int(yy.sum())})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "mlp_vs_linear")
    c.rep.add_table("Nonlinear (MLP) vs linear probe, development CV, same folds", T.round(4),
                    note="A clear MLP gain means part of the error signal is not linearly readable, so linear-probe "
                         "transfer results (Stage 4) understate what the state contains.")
    p = T[(T.scheme == "all") & (T.features == "probe")]
    if len(p):
        c.summary["mlp_minus_linear_pooled"] = float(p.mlp_minus_linear.iloc[0])


def an_deletions(c: Ctx):
    words, dels, _, _ = load_stage1(c.cfg)
    st = "post" if "post" in c.layers_avail else c.state
    dfm, H = attach_hidden(c.cfg, c.df, c.layer, st)
    dset = set(zip(dels.utt_id, dels.prev_hyp_word_idx.astype(int)))
    dfm = dfm.copy()
    dfm["del_after"] = [int((u, int(i)) in dset) for u, i in zip(dfm.utt_id, dfm.word_idx)]
    # context baseline: the word's own B-out features and those of the next hypothesis word
    nxt = dfm[["utt_id", "word_idx"] + B_OUT].copy()
    nxt["word_idx"] = nxt["word_idx"] - 1
    nxt = nxt.rename(columns={b: f"next_{b}" for b in B_OUT})
    dfm = dfm.merge(nxt, on=["utt_id", "word_idx"], how="left")
    dfm["is_last"] = dfm[f"next_{B_OUT[0]}"].isna().astype(float)
    ctx_cols = B_OUT + [f"next_{b}" for b in B_OUT] + ["is_last"]
    dm = (dfm.split == "development").to_numpy()
    dev, Hd = dfm[dm].reset_index(drop=True), H[dm]
    y, spk = dev.del_after.to_numpy(), dev.spk.to_numpy()
    n_start = int((dels.prev_hyp_word_idx == -1).sum())
    if y.sum() < 20:
        c.rep.add("Deletions", f"only {int(y.sum())} development deletions attributable to a preceding word; skipped.")
        return
    k = min(int(c.ex["n_folds"]), len(np.unique(spk)))
    folds = speaker_folds(spk, k, c.seed)
    feats = {"B-out-ctx": np.nan_to_num(dev[ctx_cols].astype(float).to_numpy(np.float32)),
             "probe(post)": np.asarray(Hd, np.float32)}
    feats["probe(post)+B-out-ctx"] = np.concatenate([feats["probe(post)"], feats["B-out-ctx"]], 1)
    scores = {}
    for name, X in feats.items():
        # one penalty per feature set, chosen on an inner speaker split of all development words
        val = inner_split(spk, c.seed)
        best = (None, -1)
        for l2 in c.cfg.probes["l2_grid"]:
            f = fit_logreg(X[~val], y[~val], class_balanced_weights(y[~val]), l2, max_iter=c.cfg.probes["max_iter"])
            a = auroc(y[val], f.decision(X[val]))
            if a > best[1]:
                best = (l2, a)
        s = np.full(len(y), np.nan)
        for fo in range(k):
            te = folds == fo
            f = fit_logreg(X[~te], y[~te], class_balanced_weights(y[~te]), best[0], max_iter=c.cfg.probes["max_iter"])
            s[te] = f.decision(X[te])
        scores[name] = s
    rows = []
    for sc, g, m in group_sets(dev, c.schemes):
        if y[m].sum() < 5:
            continue
        for name, s in scores.items():
            yy, ss, sp = y[m], s[m], spk[m]
            pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "features": name, "auroc": pt, "ci_lo": lo, "ci_hi": hi,
                         "n_deletions": int(yy.sum()), "n_words": int(m.sum())})
        a, b = scores["probe(post)+B-out-ctx"][m], scores["B-out-ctx"][m]
        yy, sp = y[m], spk[m]
        pt, lo, hi = ci(lambda ix: auroc(yy[ix], a[ix]) - auroc(yy[ix], b[ix]), sp, c.nb, c.seed)
        rows.append({"scheme": sc, "group": g, "features": "gain: probe+ctx minus ctx", "auroc": pt, "ci_lo": lo,
                     "ci_hi": hi, "n_deletions": int(yy.sum()), "n_words": int(m.sum())})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "deletions")
    c.rep.add_table(f"Deletion detection from the state after word i (layer {c.layer}, state {st}; development CV)",
                    T.round(4), note="Deletions are invisible to word-level probes because no word is produced. Here "
                    "the label is 'a reference word is missing right after hypothesis word i'. "
                    f"{n_start} deletions at the start of an utterance have no preceding word and are excluded.")


# ============================================================================ Stage 7b: controls
# These two analyses answer the two cautions from the Whisper-small pilot:
#   lexical     is the probe's gain over output confidence just word identity ("some words are often wrong")?
#   wer_matched is the group gap in error detection a group effect, or an accuracy (WER) effect?
LEX_SCORES = ["B-out", "B-lexout", "probe0+B-out", "probe+B-out", "probe+B-lexout"]
LEX_GAINS = [("probe+B-lexout", "B-lexout", "gain over output + word identity (main lexical control)"),
             ("probe+B-out", "probe0+B-out", "gain of the chosen layer over the embedding layer"),
             ("probe+B-out", "B-out", "gain over output confidence (as in Stage 3, for reference)")]


def _type_half(words: pd.Series, seed: int) -> np.ndarray:
    """Assign each word TYPE (not token) to half 0 or 1, deterministically."""
    u = pd.unique(words.astype(str))
    m = {w: int(hash_unit("typehalf", seed, w) < 0.5) for w in u}
    return words.astype(str).map(m).to_numpy()


def _unseen_scores(c: Ctx, fs: str, dev, Hd, conf, Hc, l2: float) -> np.ndarray:
    """Scores for evaluation words whose word type never occurs in the training words.
    Word types are split into two halves; a model trained on one half scores the other.
    In dev_cv mode this is crossed with speaker folds, so speakers are disjoint too."""
    need_h = fs.startswith("probe")
    hd = _type_half(dev.word_norm, c.seed)
    if c.mode == "confirmation":
        hc = _type_half(conf.word_norm, c.seed)
        out = np.full(len(conf), np.nan)
        for h in (0, 1):
            tr, te = hd != h, hc == h
            _, s = c.trainer.fit_score(dev[tr], conf[te], fs, Hd[tr] if need_h else None,
                                       Hc[te] if need_h else None, group_balanced=c.gb, l2=l2,
                                       what=f"unseen {fs} half {h}")
            out[te] = s
        return out
    spk = dev.spk.to_numpy()
    k = min(int(c.ex["n_folds"]), len(np.unique(spk)))
    folds = speaker_folds(spk, k, c.seed)
    out = np.full(len(dev), np.nan)
    for f in range(k):
        for h in (0, 1):
            tr, te = (folds != f) & (hd != h), (folds == f) & (hd == h)
            if not te.any():
                continue
            _, s = c.trainer.fit_score(dev[tr], dev[te], fs, Hd[tr] if need_h else None,
                                       Hd[te] if need_h else None, group_balanced=c.gb, l2=l2,
                                       what=f"unseen {fs} fold {f} half {h}")
            out[te] = s
    return out


def an_lexical(c: Ctx):
    dfm, H = attach_hidden(c.cfg, c.df, c.layer, c.state)
    l0 = sorted(c.layers_avail.get(c.state, [c.layer]))[0]
    dfm0, H0 = attach_hidden(c.cfg, c.df, l0, c.state)
    assert len(dfm0) == len(dfm) and (dfm0.utt_id.values == dfm.utt_id.values).all() and \
        (dfm0.word_idx.values == dfm.word_idx.values).all(), "layer-0 rows do not line up with the chosen layer"
    dev, Hd, conf, Hc = c.split(dfm, H)
    _, Hd0, _, Hc0 = c.split(dfm0, H0)
    Ev = conf if c.mode == "confirmation" else dev
    l2 = dict(getattr(c, "l2", None) or {})
    S = {}
    for fs in LEX_SCORES:
        real = "probe+B-out" if fs == "probe0+B-out" else fs
        h_d, h_c = (Hd0, Hc0) if fs == "probe0+B-out" else (Hd, Hc)
        _, s, l2[fs] = c.score(real, dev, h_d, conf, h_c, l2=l2.get(fs))
        S[fs] = s
        print(f"[7b] lexical {fs}: AUROC={auroc(Ev.y.to_numpy(), s):.4f} (l2={l2[fs]})", flush=True)
    y, spk, wt = Ev.y.to_numpy(), Ev.spk.to_numpy(), Ev.word_norm.astype(str).to_numpy()
    rows, rows_wt = [], []
    for sc, g, m in group_sets(Ev, c.schemes):
        if y[m].sum() < 5:
            continue
        yy, sp, tt = y[m], spk[m], wt[m]
        for fs in LEX_SCORES:
            ss = S[fs][m]
            pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "score": fs, "auroc": pt, "ci_lo": lo, "ci_hi": hi,
                         "n_errors": int(yy.sum()), "n_speakers": int(len(np.unique(sp)))})
            pt, lo, hi = ci(lambda ix: auroc_within_type(yy[ix], ss[ix], tt[ix]), sp, max(50, c.nb // 4), c.seed)
            rows_wt.append({"scheme": sc, "group": g, "score": fs, "auroc_within_word_type": pt, "ci_lo": lo,
                            "ci_hi": hi, "n_errors": int(yy.sum())})
        for a, b, what in LEX_GAINS:
            sa, sb = S[a][m], S[b][m]
            pt, lo, hi = ci(lambda ix: auroc(yy[ix], sa[ix]) - auroc(yy[ix], sb[ix]), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "score": f"{a} minus {b}", "auroc": pt, "ci_lo": lo,
                         "ci_hi": hi, "n_errors": int(yy.sum()), "n_speakers": int(len(np.unique(sp))),
                         "meaning": what})
    T, W = pd.DataFrame(rows), pd.DataFrame(rows_wt)
    write_table(T, c.rep.dir / "lexical_control")
    write_table(W, c.rep.dir / "lexical_within_type")
    c.rep.add_table(f"Word-identity control (layer {c.layer} {c.state}; embedding layer = {l0})", T.round(4),
                    note="B-lexout = output confidence + word frequency, length, position, name flag and the word's "
                         "identity (hashed). probe0 = the same probe on the embedding layer, which holds little more "
                         "than the word itself. If 'probe+B-lexout minus B-lexout' stays clearly above zero, the hidden "
                         "state knows about errors beyond which word it is.")
    c.rep.add_table("AUROC among occurrences of the same word only", W.round(4),
                    note="Each word type is scored separately and the results are averaged (weighted by count). Word "
                         "identity cannot help here, so any score above 0.5 separates right from wrong readings of the "
                         "same word. Compare probe+B-out with B-out and with probe0+B-out.")
    # unseen word types
    U = {}
    for fs in ["B-out", "probe", "probe+B-out"]:
        U[fs] = _unseen_scores(c, fs, dev, Hd, conf, Hc, l2.get(fs) or c.l2.get(fs, 1e-2))
        print(f"[7b] unseen-type {fs}: AUROC={auroc(y, U[fs]):.4f}", flush=True)
    rows = []
    for sc, g, m in group_sets(Ev, c.schemes):
        if y[m].sum() < 5:
            continue
        yy, sp = y[m], spk[m]
        for fs, s in U.items():
            ss = s[m]
            pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
            rows.append({"scheme": sc, "group": g, "score": fs, "auroc": pt, "ci_lo": lo, "ci_hi": hi,
                         "n_errors": int(yy.sum())})
        sa, sb = U["probe+B-out"][m], U["B-out"][m]
        pt, lo, hi = ci(lambda ix: auroc(yy[ix], sa[ix]) - auroc(yy[ix], sb[ix]), sp, c.nb, c.seed)
        rows.append({"scheme": sc, "group": g, "score": "probe+B-out minus B-out", "auroc": pt, "ci_lo": lo,
                     "ci_hi": hi, "n_errors": int(yy.sum())})
    Tu = pd.DataFrame(rows)
    write_table(Tu, c.rep.dir / "lexical_unseen_words")
    c.rep.add_table("Words never seen in training (word types split in two halves)", Tu.round(4),
                    note="Every evaluated word belongs to a word type that does not occur in the training words, so "
                         "the probe cannot have memorized how error-prone that word is. A gain over B-out here is "
                         "error knowledge that generalizes to new words.")
    pooled = T[(T.scheme == "all")].set_index("score").auroc
    c.summary["lexical"] = {k: float(pooled[k]) for k in pooled.index}
    pu = Tu[(Tu.scheme == "all")].set_index("score").auroc
    c.summary["unseen_words"] = {k: float(pu[k]) for k in pu.index}


def _wer_tables(c: Ctx):
    """Per-utterance and per-speaker WER from Stage 1."""
    _, _, utts, _ = load_stage1(c.cfg)
    man = load_manifests(c.cfg.paths, c.cfg.corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    u = utts.merge(man[["utt_id", "spk"]], on="utt_id")
    u["n_err"] = u.subs + u.dels + u.ins
    u["utt_wer"] = u.n_err / u.n_ref_words.clip(lower=1)
    s = u.groupby("spk").agg(n_err=("n_err", "sum"), ref=("n_ref_words", "sum")).reset_index()
    s["wer"] = s.n_err / s.ref.clip(lower=1)
    return u[["utt_id", "utt_wer"]], s[["spk", "wer"]]


def _subsample(y: np.ndarray, n_pos: int, n_neg: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    take = np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False),
                           rng.choice(neg, min(n_neg, len(neg)), replace=False)])
    return np.sort(take)


def an_wer_matched(c: Ctx):
    E = c.E.copy()
    uw, sw = _wer_tables(c)
    E = E.merge(uw, on="utt_id", how="left").merge(sw, on="spk", how="left")
    gw = E.groupby("group").apply(lambda d: d.drop_duplicates("spk").wer.mean(), include_groups=False)
    ref = str(gw.idxmin())
    others = [str(g) for g in gw.index if str(g) != ref]
    # speaker WER bands: each non-reference group split at its median speaker WER
    E["band"] = E.group.astype(str)
    band_info = []
    for g in others:
        sp = E[E.group.astype(str) == g].drop_duplicates("spk")[["spk", "wer"]].sort_values("wer")
        cut = float(sp.wer.median())
        low = set(sp.spk[sp.wer <= cut])
        mg = (E.group.astype(str) == g).to_numpy()
        E.loc[mg, "band"] = np.where(E.spk[mg].isin(low), f"{g}:low-WER", f"{g}:high-WER")
        for b, ss in ((f"{g}:low-WER", sp[sp.wer <= cut]), (f"{g}:high-WER", sp[sp.wer > cut])):
            band_info.append({"band": b, "n_speakers": len(ss), "wer_min": ss.wer.min(), "wer_max": ss.wer.max(),
                              "speakers": " ".join(ss.spk)})
    rs = E[E.group.astype(str) == ref].drop_duplicates("spk")
    band_info.insert(0, {"band": ref, "n_speakers": len(rs), "wer_min": rs.wer.min(), "wer_max": rs.wer.max(),
                         "speakers": " ".join(rs.spk)})
    BI = pd.DataFrame(band_info)
    c.rep.add_table(f"WER bands (reference group = {ref}, lowest mean speaker WER)", BI.round(4),
                    note="Each other group is split at its median speaker WER. If the low-WER band looks like the "
                         "reference group and the high-WER band does not, the group gap is mostly an accuracy effect.")
    y, spk, bands = E.y.to_numpy(), E.spk.to_numpy(), E.band.to_numpy()
    rows = []
    for b in [ref] + [x for g in others for x in (f"{g}:low-WER", f"{g}:high-WER")]:
        m = bands == b
        if y[m].sum() < 5:
            continue
        yy, sp = y[m], spk[m]
        for fs in ["B-out", "probe", "probe+B-out"]:
            ss = E[f"s_{fs}"].to_numpy()[m]
            pt, lo, hi = ci(lambda ix: auroc(yy[ix], ss[ix]), sp, c.nb, c.seed)
            rows.append({"band": b, "score": fs, "auroc": pt, "ci_lo": lo, "ci_hi": hi, "n_errors": int(yy.sum()),
                         "n_speakers": int(len(np.unique(sp)))})
        sa, sb = E["s_probe+B-out"].to_numpy()[m], E["s_B-out"].to_numpy()[m]
        pt, lo, hi = ci(lambda ix: auroc(yy[ix], sa[ix]) - auroc(yy[ix], sb[ix]), sp, c.nb, c.seed)
        rows.append({"band": b, "score": "probe+B-out minus B-out", "auroc": pt, "ci_lo": lo, "ci_hi": hi,
                     "n_errors": int(yy.sum()), "n_speakers": int(len(np.unique(sp)))})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "wer_bands_auroc")
    c.rep.add_table("Error detection by WER band (pooled probe from Stage 7 scores)", T.round(4))
    # speaker level: does AUROC fall with WER inside a group (no group confound)?
    spk_rows = []
    for s_, d in E.groupby("spk"):
        if d.y.sum() >= 5:
            spk_rows.append({"spk": s_, "group": str(d.group.iloc[0]), "wer": float(d.wer.iloc[0]),
                             "auroc_probe+B-out": auroc(d.y.to_numpy(), d["s_probe+B-out"].to_numpy()),
                             "auroc_B-out": auroc(d.y.to_numpy(), d["s_B-out"].to_numpy())})
    SP = pd.DataFrame(spk_rows)
    corr = []
    for g in others + ["all"]:
        d = SP if g == "all" else SP[SP.group == g]
        if len(d) >= 5:
            for col in ["auroc_probe+B-out", "auroc_B-out"]:
                corr.append({"speakers": g, "y": col, "stat": "spearman rho with speaker WER",
                             "value": spearmanr(d.wer, d[col]).statistic, "p": np.nan, "n_speakers": len(d)})
    if len(SP) >= 5 and SP.group.nunique() == 2:
        import statsmodels.formula.api as smf
        d = SP.assign(is_ref=(SP.group == ref).astype(int), auc=SP["auroc_probe+B-out"])
        r = smf.ols("auc ~ wer + is_ref", d).fit()
        for term in ["wer", "is_ref"]:
            corr.append({"speakers": "all", "y": "auroc_probe+B-out", "stat": f"OLS coef[{term}] (auroc ~ wer + is_ref)",
                         "value": float(r.params[term]), "p": float(r.pvalues[term]), "n_speakers": len(d)})
    C = pd.DataFrame(corr)
    write_table(C, c.rep.dir / "wer_speaker_trend")
    c.rep.add_table("Speaker-level trend of detection quality with WER", C.round(4),
                    note="The rows for a single group test the accuracy explanation without any group difference. "
                         "The OLS row asks whether being in the reference group still matters once WER is in the "
                         "model; with few reference speakers it is descriptive only.")
    # utterance-WER strata: compare groups at the same utterance error rate, standardized to the reference mix
    edges = [0.0, 0.1, 0.2, 0.35, np.inf]
    E["ubin"] = pd.cut(E.utt_wer.fillna(0), edges, right=False, labels=["<0.10", "0.10-0.20", "0.20-0.35", ">=0.35"])
    rows = []
    for (b, g), d in E.groupby(["ubin", "group"], observed=True):
        if d.y.sum() >= 5 and (d.y == 0).sum() >= 5:
            for fs in ["B-out", "probe+B-out"]:
                rows.append({"utt_wer_bin": str(b), "group": str(g), "score": fs,
                             "auroc": auroc(d.y.to_numpy(), d[f"s_{fs}"].to_numpy()), "n_errors": int(d.y.sum()),
                             "n_words": len(d)})
    U = pd.DataFrame(rows)
    write_table(U, c.rep.dir / "wer_utterance_strata")
    c.rep.add_table("AUROC within utterance-WER strata", U.round(4),
                    note="Words are grouped by the error rate of their own utterance, so both groups are compared at "
                         "the same local accuracy.")
    std_rows = []
    ub = E.ubin.astype(str).to_numpy()
    for g in others:
        mref, mg = (E.group.astype(str) == ref).to_numpy(), (E.group.astype(str) == g).to_numpy()
        m = mref | mg
        yy, sp, bb, gg = y[m], spk[m], ub[m], np.where(mref[m], "ref", "g")
        for fs in ["B-out", "probe+B-out"]:
            ss = E[f"s_{fs}"].to_numpy()[m]

            def std_diff(ix, yy=yy, ss=ss, bb=bb, gg=gg):
                y_, s_, b_, g_ = yy[ix], ss[ix], bb[ix], gg[ix]
                num_r = num_g = den = 0.0
                for k in np.unique(b_):
                    r_, o_ = (b_ == k) & (g_ == "ref"), (b_ == k) & (g_ == "g")
                    if min(y_[r_].sum(), (y_[r_] == 0).sum(), y_[o_].sum(), (y_[o_] == 0).sum()) < 5:
                        continue
                    w = float(y_[r_].sum())   # weight = reference group's errors in this stratum
                    num_r += w * auroc(y_[r_], s_[r_])
                    num_g += w * auroc(y_[o_], s_[o_])
                    den += w
                return (num_r - num_g) / den if den else float("nan")
            pt, lo, hi = ci_strat(std_diff, sp, gg, c.nb, c.seed)
            std_rows.append({"reference": ref, "group": g, "score": fs,
                             "auroc_gap_ref_minus_group_at_same_utt_wer": pt, "ci_lo": lo, "ci_hi": hi})
        raw = auroc(y[mref], E["s_probe+B-out"].to_numpy()[mref]) - auroc(y[mg], E["s_probe+B-out"].to_numpy()[mg])
        std_rows.append({"reference": ref, "group": g, "score": "probe+B-out (unmatched, for comparison)",
                         "auroc_gap_ref_minus_group_at_same_utt_wer": raw, "ci_lo": np.nan, "ci_hi": np.nan})
    STD = pd.DataFrame(std_rows)
    write_table(STD, c.rep.dir / "wer_standardized_gap")
    c.rep.add_table("Group gap in AUROC after matching on utterance WER", STD.round(4),
                    note="Per-stratum AUROC differences, averaged with the reference group's error counts as weights. "
                         "If the matched gap is much smaller than the unmatched gap, accuracy explains most of it.")
    c.summary["wer_matched_gap"] = {f"{r.group}:{r.score}": r.auroc_gap_ref_minus_group_at_same_utt_wer
                                    for r in STD.itertuples()}
    _wer_transfer(c, ref, others)


def _wer_transfer(c: Ctx, ref: str, others: list[str]):
    """Stage 4's noise/rotation split, repeated for low-WER and high-WER speakers of each other group.
    Probes use the 'probe' feature set; training sets are size-matched to the reference group (as D1)."""
    dfm, H = attach_hidden(c.cfg, c.df, c.layer, c.state)
    dev, Hd, conf, Hc = c.split(dfm, H)
    Ev, He = (conf, Hc) if c.mode == "confirmation" else (dev, Hd)
    _, sw = _wer_tables(c)
    Ev = Ev.merge(sw, on="spk", how="left")
    l2 = (getattr(c, "l2", None) or {}).get("probe", 1e-2)
    fs = "probe"
    gd, ge = dev.group.astype(str).to_numpy(), Ev.group.astype(str).to_numpy()
    rd = gd == ref
    n_pos, n_neg = int(dev.y[rd].sum()), int((dev.y[rd] == 0).sum())
    k = int(c.ex["n_folds"])

    def own_scores(g):
        """Scores on Ev rows of group g from a probe trained on group g (size-matched)."""
        md, me = np.flatnonzero(gd == g), np.flatnonzero(ge == g)
        out = np.full(len(Ev), np.nan)
        if c.mode == "confirmation":
            tr = md if g == ref else md[_subsample(dev.y.to_numpy()[md], n_pos, n_neg, c.seed)]
            _, s = c.trainer.fit_score(dev.iloc[tr], Ev.iloc[me], fs, Hd[tr], He[me], l2=l2, what=f"own {g}")
            out[me] = s
            return out
        spk = dev.spk.to_numpy()[md]
        kk = min(k, len(np.unique(spk)))
        folds = speaker_folds(spk, kk, c.seed)
        for f in range(kk):
            tr, te = md[folds != f], md[folds == f]
            if g != ref:
                tr = tr[_subsample(dev.y.to_numpy()[tr], n_pos, n_neg, c.seed + f)]
            _, s = c.trainer.fit_score(dev.iloc[tr], dev.iloc[te], fs, Hd[tr], Hd[te], l2=l2, what=f"own {g} f{f}")
            out[te] = s   # dev_cv: Ev is dev, so row positions match
        return out

    ref_tr = np.flatnonzero(rd)
    S_own = {g: own_scores(g) for g in [ref] + others}
    S_nat = np.full(len(Ev), np.nan)
    for g in others:
        me = np.flatnonzero(ge == g)
        _, s = c.trainer.fit_score(dev.iloc[ref_tr], Ev.iloc[me], fs, Hd[ref_tr], He[me], l2=l2,
                                   what=f"{ref}->{g}")
        S_nat[me] = s
    y, spk = Ev.y.to_numpy(), Ev.spk.to_numpy()
    rows = []
    mref = ge == ref
    for g in others:
        sp_g = Ev[ge == g].drop_duplicates("spk")
        cut = float(sp_g.wer.median())
        for band, sel in (("all", np.ones(len(Ev), bool)), ("low-WER", (Ev.wer <= cut).to_numpy()),
                          ("high-WER", (Ev.wer > cut).to_numpy())):
            mg = (ge == g) & sel
            if y[mg].sum() < 5:
                continue
            m = mref | mg
            yy, sp, isref = y[m], spk[m], mref[m]
            s_self = S_own[ref][m]
            s_own = S_own[g][m]
            s_nat = S_nat[m]

            def comp(ix, which, yy=yy, isref=isref, s_self=s_self, s_own=s_own, s_nat=s_nat):
                y_, r_ = yy[ix], isref[ix]
                t_ref = auroc(y_[r_], s_self[ix][r_])
                t_own = auroc(y_[~r_], s_own[ix][~r_])
                t_nat = auroc(y_[~r_], s_nat[ix][~r_])
                return {"T_ref_self": t_ref, "T_group_own": t_own, f"T_{ref}_to_group": t_nat,
                        "noise_N": t_ref - t_own, "rotation_R": t_own - t_nat}[which]
            for which in ["T_ref_self", "T_group_own", f"T_{ref}_to_group", "noise_N", "rotation_R"]:
                pt, lo, hi = ci_strat(lambda ix, w=which: comp(ix, w), sp, isref, c.nb, c.seed)
                rows.append({"reference": ref, "group": g, "band": band,
                             "wer_range": f"{sp_g.wer.min():.3f}-{sp_g.wer.max():.3f}" if band == "all" else
                             (f"<= {cut:.3f}" if band == "low-WER" else f"> {cut:.3f}"),
                             "metric": which, "value": pt, "ci_lo": lo, "ci_hi": hi,
                             "n_errors_group": int(y[mg].sum()), "n_speakers_group": int(len(np.unique(spk[mg])))})
    T = pd.DataFrame(rows)
    write_table(T, c.rep.dir / "wer_transfer")
    c.rep.add_table(f"Noise and rotation by WER band (feature set `probe`, layer {c.layer} {c.state})", T.round(4),
                    note="noise_N = reference group's own AUROC minus the group's own AUROC (errors harder to detect). "
                         "rotation_R = the group's own probe minus the reference-trained probe on the same words "
                         "(the signal points elsewhere). Training sets are size-matched to the reference group. If N "
                         "shrinks toward zero in the low-WER band, the noise part is an accuracy effect. "
                         + ("In dev_cv mode the reference group's own AUROC comes from cross-validation over its few "
                            "development speakers, so it is trained on fewer speakers than the other probes."
                            if c.mode != "confirmation" else ""))
    c.summary["wer_transfer"] = {f"{r.group}:{r.band}:{r.metric}": r.value for r in T.itertuples()
                                 if r.metric in ("noise_N", "rotation_R")}


FUNCS = {"scores": an_scores, "error_types": an_error_types, "confident_errors": an_confident_errors,
         "conditional": an_conditional, "budgets": an_budgets, "calibration": an_calibration,
         "speakers": an_speakers, "layer_profile": an_layer_profile, "logit_lens": an_logit_lens, "mlp": an_mlp,
         "deletions": an_deletions, "lexical": an_lexical, "wer_matched": an_wer_matched}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    ap.add_argument("--analyses", nargs="*", default=None, choices=ALL + CONTROLS)
    ap.add_argument("--report-stage", default="7", help="7 (exploratory) or 7b (word-identity and WER controls)")
    args = ap.parse_args()
    if args.analyses is None:
        args.analyses = CONTROLS if args.report_stage == "7b" else ALL
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    title = ("Controls: word identity and WER matching" if args.report_stage == "7b" else "Exploratory analyses")
    rep = Report(args.report_stage, cfg, title=f"{title} (eval = {cfg.explore['eval']})")
    rep.add("Status", "**Exploratory.** None of these numbers is a primary outcome. "
            + ("Computed with speaker-grouped cross-validation on development speakers only; confirmation speakers "
               "were not used." if cfg.explore["eval"] == "dev_cv" else
               "Fitted on development speakers and evaluated on confirmation speakers."))
    c = Ctx(cfg, rep, args)
    todo = list(args.analyses)
    if set(todo) & NEEDS_SCORES and "scores" not in todo:
        todo = ["scores"] + todo
    status, skip = [], set()
    for name in todo:
        if name in skip:
            status.append({"analysis": name, "status": "skipped (scores failed)", "seconds": 0, "error": ""})
            continue
        t0 = time.time()
        try:
            FUNCS[name](c)
            status.append({"analysis": name, "status": "ok", "seconds": round(time.time() - t0, 1), "error": ""})
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc()
            print(tb, flush=True)
            status.append({"analysis": name, "status": "FAILED", "seconds": round(time.time() - t0, 1),
                           "error": f"{type(e).__name__}: {e}"})
            (rep.dir / f"error_{name}.txt").write_text(tb)
            if name == "scores":
                skip |= NEEDS_SCORES
        print(f"[7] {name}: {status[-1]['status']} ({status[-1]['seconds']} s)", flush=True)
    S = pd.DataFrame(status)
    write_table(S, rep.dir / "analysis_status")
    rep.sections.insert(0, ("Analyses run", S.to_markdown(index=False)))
    for r in status:
        rep.check(f"explore:{r['analysis']}", r["status"] == "ok" if not r["status"].startswith("skipped") else None,
                  r["error"], kind="info", blocking=False)
    write_json(c.summary, rep.dir / "summary.json")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
