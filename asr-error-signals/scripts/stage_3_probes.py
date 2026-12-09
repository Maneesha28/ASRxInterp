#!/usr/bin/env python
"""Stage 3 (RQ1): word-level error probes vs output-confidence and shortcut baselines.

Steps: layer sweep (5-fold speaker CV on the sweep subset) -> choose layer/state ->
main fit on development, evaluate on confirmation (pooled, per group) -> paired
differences vs B-out / B-all -> control task (C2) -> sentence control -> C3 rerun ->
gate G1.
"""
from __future__ import annotations

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aes.config import load_config  # noqa: E402
from aes.data.manifest import PARALLEL  # noqa: E402
from aes.io import hash_unit, write_json, write_table  # noqa: E402
from aes.probes.data import attach_hidden, load_analysis, stored_layers  # noqa: E402
from aes.probes.features import FEATURE_SETS, permute_within_type  # noqa: E402
from aes.probes.protocol import (ProbeTrainer, assert_speaker_disjoint, metric_rows,  # noqa: E402
                                 paired_diff_rows, speaker_folds)
from aes.runlog import Report, seed_everything  # noqa: E402
from aes.stats.bootstrap import holm  # noqa: E402
from aes.stats.metrics import auroc, auroc_within_type, platt_fit  # noqa: E402
from aes.stats.mixed import mixed_logistic  # noqa: E402


def probe_dir(cfg):
    d = cfg.paths.probes / cfg.model_tag / cfg.corpus_set
    d.mkdir(parents=True, exist_ok=True)
    return d


def savefig(fig, path_no_ext):
    fig.tight_layout()
    fig.savefig(str(path_no_ext) + ".png", dpi=150)
    fig.savefig(str(path_no_ext) + ".pdf")
    plt.close(fig)


def layer_sweep(cfg, rep, df, trainer):
    layers = stored_layers(cfg, "sweep")
    tier = "sweep"
    if not layers or not any(layers.values()):
        layers, tier = stored_layers(cfg, "fixed"), "fixed"
        if cfg.acts.get("all_layers"):
            n = sum(len(v) for v in layers.values())
            rep.add("Layer sweep", f"All layers were stored for every word, so the sweep used those ({n} layer-state pairs).")
        else:
            rep.deviation("Sweep subset is empty; the layer sweep used the seven fixed depths instead of all layers.")
    dev = df[df.split == "development"]
    rows = []
    cap = cfg.acts["sweep_cap_words"]
    for state, ls in layers.items():
        for layer in ls:
            sub, H = attach_hidden(cfg, dev, layer, state, tier)
            if len(sub) > cap:
                keep = np.argsort([hash_unit("sweepcap", cfg.seed, u, w) for u, w in zip(sub.utt_id, sub.word_idx)])[:cap]
                keep.sort()
                sub, H = sub.iloc[keep].reset_index(drop=True), H[keep]
            spk = sub.spk.to_numpy()
            k = min(cfg.probes["n_folds"], len(np.unique(spk)))
            folds = speaker_folds(spk, k, cfg.seed)
            for f in range(k):
                te = folds == f
                if sub.y[te].nunique() < 2 or sub.y[~te].nunique() < 2:
                    continue
                fit, s = trainer.fit_score(sub[~te], sub[te], "probe", H[~te], H[te], what=f"sweep L{layer} {state} f{f}")
                rows.append({"layer": layer, "state": state, "fold": f, "auroc": auroc(sub.y.to_numpy()[te], s),
                             "l2": fit.l2, "n_words": int(te.sum()), "n_errors": int(sub.y[te].sum())})
            print(f"[3] sweep layer {layer} {state}: done", flush=True)
    sw = pd.DataFrame(rows)
    summ = sw.groupby(["layer", "state"]).agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                                              n_folds=("fold", "nunique")).reset_index()
    return sw, summ, tier


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("3", cfg, title="Word-level error probes (RQ1)")
    out = probe_dir(cfg)
    trainer = ProbeTrainer(cfg)
    nb = cfg.probes["n_boot"]
    df = load_analysis(cfg)
    df = df[df.split.isin(["development", "confirmation"])].reset_index(drop=True)
    rep.add("Data", f"{len(df)} words, {int(df.y.sum())} wrong; dev speakers {df[df.split == 'development'].spk.nunique()}, "
            f"conf speakers {df[df.split == 'confirmation'].spk.nunique()}")

    # ---------------------------------------------------------------- 1. layer sweep
    sw, summ, tier = layer_sweep(cfg, rep, df, trainer)
    write_table(sw, out / "layer_sweep_folds")
    write_table(summ, out / "layer_sweep")
    best = summ.sort_values("auroc_mean", ascending=False).iloc[0]
    layer, state = int(best.layer), str(best.state)
    rep.add_table("Layer sweep (mean 5-fold development AUROC)", summ.round(4))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for st, g in summ.groupby("state"):
        ax.errorbar(g.layer, g.auroc_mean, yerr=g.auroc_sd, marker="o", label=st, capsize=2)
    ax.set_xlabel("decoder hidden-state index")
    ax.set_ylabel("dev AUROC (5-fold speaker CV)")
    ax.set_title(cfg.model_tag)
    ax.legend()
    savefig(fig, rep.dir / "auroc_by_layer")
    stored_fixed = stored_layers(cfg, "fixed").get(state, [])
    sel = {"model": cfg.model, "corpus_set": cfg.corpus_set, "layer": layer, "state": state,
           "dev_auroc": float(best.auroc_mean), "sweep_tier": tier}
    if layer not in stored_fixed:
        rep.check("chosen layer is stored at full scale", False,
                  f"best layer {layer} ({state}) not among fixed layers {stored_fixed}. Re-extract it: add "
                  f"`acts: {{extra_layers: [{layer}]}}` to the config, delete outputs/words+acts for this model, and "
                  "rerun Stage 1/2 (the plan requires this to be stated in the report).")
        write_json(sel, out / "selection.json")
        return rep.finish()
    rep.add("Chosen layer", f"hidden-state index **{layer}**, state **{state}** (dev AUROC {best.auroc_mean:.4f})")

    # ---------------------------------------------------------------- 2. main fit
    dfm, H = attach_hidden(cfg, df, layer, state, "fixed")
    dev_m = (dfm.split == "development").to_numpy()
    dev, conf = dfm[dev_m].reset_index(drop=True), dfm[~dev_m].reset_index(drop=True)
    Hd, Hc = H[dev_m], H[~dev_m]
    assert_speaker_disjoint(dev.spk, conf.spk, "main split")
    rep.check("C1 zero speaker overlap in every fit", True, "asserted in code for every fit (sweep, inner, OOF, main)")
    gb = bool(cfg.probes["group_balanced_main_fit"])
    y_c, spk_c, grp_c = conf.y.to_numpy(), conf.spk.to_numpy(), conf.group.to_numpy()
    base = {"model": cfg.model, "corpus": cfg.corpus_set, "layer": layer, "state": state, "train_group": "all",
            "analysis": "main"}
    rows, scores, fits = [], {}, {}
    for fs in [f for f in FEATURE_SETS if f != "control"]:
        need_h = FEATURE_SETS[fs][0]
        fit, s = trainer.fit_score(dev, conf, fs, Hd if need_h else None, Hc if need_h else None, group_balanced=gb,
                                   what=f"main {fs}")
        oof = trainer.oof_scores(dev, fs, Hd if need_h else None, fit.l2, group_balanced=gb)
        ok = ~np.isnan(oof)
        pl = platt_fit(oof[ok], dev.y.to_numpy()[ok])
        scores[fs], fits[fs] = s, fit
        rows += metric_rows({**base, "feature_set": fs, "l2": fit.l2}, y_c, s, spk_c, grp_c, nb, cfg.seed, platt=pl)
        print(f"[3] main {fs}: AUROC={auroc(y_c, s):.4f} l2={fit.l2}", flush=True)
    # persist the probe for Stage 5 and per-word scores for Stages 4/6
    pf = fits["probe"].fit
    np.savez(out / "probe_main.npz", w=pf.w, b=pf.b, mean=pf.mean, std=pf.std, layer=layer, state=state, l2=pf.l2)
    sc = conf[["utt_id", "word_idx", "spk", "group", "y"]].copy()
    for fs, s in scores.items():
        sc[f"score_{fs}"] = s
    write_table(sc, out / "scores_confirmation")

    # ---------------------------------------------------------------- 3. paired differences
    diffs = []
    for a, b in (("probe+B-out", "B-out"), ("probe+B-all", "B-all"), ("probe", "B-out")):
        diffs += paired_diff_rows({**base, "feature_set": f"{a} minus {b}"}, y_c, scores[a], scores[b], spk_c, grp_c,
                                  nb, cfg.seed)
    dd = pd.DataFrame(diffs)
    dd["p_holm"] = holm(dd["p_boot"].tolist())
    rows += dd.to_dict("records")

    # ---------------------------------------------------------------- 4. control task (C2)
    y_perm_tr = permute_within_type(dev.y.to_numpy(), dev.word_norm, cfg.seed)
    y_perm_te = permute_within_type(y_c, conf.word_norm, cfg.seed + 1)
    fit_c, s_c = trainer.fit_score(dev, conf, "control", Hd, Hc, y_train=y_perm_tr, group_balanced=gb, what="control")
    auc_ctrl = auroc(y_perm_te, s_c)
    auc_ctrl_true = auroc(y_c, s_c)
    auc_ctrl_wt = auroc_within_type(y_perm_te, s_c, conf.word_norm)
    rows.append({**base, "feature_set": "control", "test_group": "pooled", "metric": "auroc_within_type_vs_permuted",
                 "value": auc_ctrl_wt, "n_words": len(y_c), "n_errors": int(y_perm_te.sum())})
    rows.append({**base, "feature_set": "control", "test_group": "pooled", "metric": "auroc_vs_permuted",
                 "value": auc_ctrl, "n_words": len(y_c), "n_errors": int(y_perm_te.sum())})
    rows.append({**base, "feature_set": "control", "test_group": "pooled", "metric": "auroc_vs_true",
                 "value": auc_ctrl_true, "n_words": len(y_c), "n_errors": int(y_c.sum())})
    rep.check("C2 control-task AUROC within 0.03 of 0.5", abs(auc_ctrl - 0.5) <= 0.03,
              f"AUROC vs within-type-permuted test labels = {auc_ctrl:.4f}; vs true labels = {auc_ctrl_true:.4f}. "
              "Permuting within word type keeps per-type error rates, so a probe that encodes word identity can "
              "exceed 0.5 here; compare with B-lex. Diagnostic (not the plan's test): within-type AUROC vs "
              f"permuted labels = {auc_ctrl_wt:.4f}.")

    # ---------------------------------------------------------------- 5. sentence control
    if set(cfg.corpora) & PARALLEL:
        half = dfm.sentence_id.map(lambda s: hash_unit("sent-half", cfg.seed, s) < 0.5).to_numpy()
        tr_m, te_m = dev_m & half, (~dev_m) & (~half)
        trs, tes = dfm[tr_m].reset_index(drop=True), dfm[te_m].reset_index(drop=True)
        assert not (set(trs.sentence_id) & set(tes.sentence_id)), "sentence control: sentence overlap"
        sbase = {**base, "analysis": "sentence_control"}
        ssc = {}
        for fs in ("probe", "B-out", "probe+B-out"):
            need_h = FEATURE_SETS[fs][0]
            _, ssc[fs] = trainer.fit_score(trs, tes, fs, H[tr_m] if need_h else None, H[te_m] if need_h else None,
                                           group_balanced=gb, what=f"sentence control {fs}")
            rows += metric_rows({**sbase, "feature_set": fs}, tes.y.to_numpy(), ssc[fs], tes.spk.to_numpy(),
                                tes.group.to_numpy(), nb, cfg.seed)
        rows += paired_diff_rows({**sbase, "feature_set": "probe+B-out minus B-out"}, tes.y.to_numpy(),
                                 ssc["probe+B-out"], ssc["B-out"], tes.spk.to_numpy(), tes.group.to_numpy(), nb, cfg.seed)
        rep.add("Sentence control", f"train: {len(trs)} words / {trs.sentence_id.nunique()} sentences; "
                f"test: {len(tes)} words / {tes.sentence_id.nunique()} sentences, disjoint by speaker and sentence")

    # ---------------------------------------------------------------- 6. C3 reproducibility
    seed_everything(cfg.seed)
    fit2, s2 = trainer.fit_score(dev, conf, "probe", Hd, Hc, group_balanced=gb, what="C3 rerun")
    a1, a2 = auroc(y_c, scores["probe"]), auroc(y_c, s2)
    rep.check("C3 rerun reproduces metrics to three decimals", round(a1, 3) == round(a2, 3),
              f"AUROC {a1:.5f} vs {a2:.5f}")

    # ---------------------------------------------------------------- outputs
    pm = pd.DataFrame(rows)
    pm["inferential"] = pm["n_speakers"].fillna(0) >= cfg.probes["min_speakers_inferential"]
    cols = ["model", "corpus", "layer", "state", "feature_set", "train_group", "test_group", "metric", "value", "ci_lo",
            "ci_hi", "n_words", "n_errors", "n_speakers", "analysis", "l2", "p_boot", "p_holm", "inferential"]
    pm = pm[[c for c in cols if c in pm.columns]]
    write_table(pm, out / "probe_metrics")
    write_table(pm, rep.dir / "probe_metrics")
    view = pm[(pm.analysis == "main") & (pm.metric.isin(["auroc", "auroc_diff"])) & (pm.test_group == "pooled")]
    rep.add_table("Confirmation speakers, pooled", view[["feature_set", "metric", "value", "ci_lo", "ci_hi",
                                                          "n_words", "n_errors", "n_speakers"]].round(4))
    pg = pm[(pm.analysis == "main") & (pm.metric == "auroc") & (pm.feature_set.isin(["probe", "B-out", "probe+B-out"]))]
    rep.add_table("AUROC per group (confirmation)", pg[["feature_set", "test_group", "value", "ci_lo", "ci_hi",
                                                         "n_words", "n_errors", "n_speakers", "inferential"]].round(4),
                  note=f"Groups with fewer than {cfg.probes['min_speakers_inferential']} speakers are descriptive only.")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    groups = [g for g in pg.test_group.unique()]
    for k, fs in enumerate(["B-out", "probe", "probe+B-out"]):
        g = pg[pg.feature_set == fs].set_index("test_group").reindex(groups)
        x = np.arange(len(groups)) + (k - 1) * 0.25
        ax.errorbar(x, g.value, yerr=[g.value - g.ci_lo, g.ci_hi - g.value], fmt="o", label=fs, capsize=2)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("AUROC (confirmation)")
    ax.legend()
    savefig(fig, rep.dir / "probe_vs_bout_by_group")

    # ---------------------------------------------------------------- mixed model (key contrast)
    try:
        md = conf.assign(score=(scores["probe+B-out"] - scores["probe+B-out"].mean()) / scores["probe+B-out"].std(),
                         ycorrect=1 - conf.y).dropna(subset=["group"])
        if md.group.nunique() > 1:
            mm = mixed_logistic(md, "ycorrect ~ score * C(group)", {"spk": "0 + C(spk)", "sent": "0 + C(sentence_id)"},
                                cfg.probes["mixed_model_max_words"], cfg.seed)
            write_table(mm, rep.dir / "mixed_model_probe_bout")
            rep.add_table("Mixed logistic: correctness ~ score x group + (1|speaker) + (1|sentence) [exploratory]",
                          mm.round(4))
    except Exception as e:  # noqa: BLE001
        rep.add("Mixed model", f"not fitted: {e}")

    # ---------------------------------------------------------------- gate G1
    g1 = dd[(dd.feature_set == "probe+B-out minus B-out") & (dd.test_group == "pooled")].iloc[0]
    g1_yes = bool(g1.ci_lo > 0)
    rep.check("G1 hidden state adds to B-out (CI excludes zero)", g1_yes,
              f"dAUROC={g1.value:.4f} [{g1.ci_lo:.4f}, {g1.ci_hi:.4f}], {int(g1.n_speakers)} speakers",
              kind="gate", blocking=False)
    sel["g1_pass"] = g1_yes
    sel["score_for_downstream"] = "probe" if g1_yes else "B-out"
    write_json(sel, out / "selection.json")
    rep.add("Gate G1", ("The hidden state adds to B-out; Stages 4 and 6 use the probe." if g1_yes else
                        "The interval includes zero (or is below it). Per the plan: drop the claim that the model knows "
                        "more than it shows; Stages 4 and 6 carry B-out forward as the score."))
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
