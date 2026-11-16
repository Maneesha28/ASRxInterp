#!/usr/bin/env python
"""Stage 6 (RQ4): a fairer confidence estimate. Estimators S1-S7 trained/calibrated on
development speakers; evaluated per group on confirmation speakers, leave-one-group-out
(corpora with >= 3 groups), and unchanged on external corpora. F1-F3."""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from aes.config import load_config
from aes.confidence.estimators import assert_no_external, fit_group_dro, train_estimators
from aes.data.manifest import EXTERNAL
from aes.io import hash_unit, read_json, write_table
from aes.probes.data import attach_hidden, load_analysis
from aes.probes.features import FORBIDDEN, build_features
from aes.probes.logreg import fit_logreg
from aes.probes.protocol import train_weights
from aes.runlog import Report, seed_everything
from aes.stats.bootstrap import bootstrap_ci, resample_indices
from aes.stats.metrics import auroc, calibration

EXTERNAL_SCHEME = {"fairspeech": "ethnicity", "edacc": "first_language", "coraal": "dialect_region"}


def per_group_eval(ests, df, H, n_hash, budget, base, nb, seed):
    rows, summ = [], []
    y = df["y"].to_numpy()
    spk = df["spk"].to_numpy()
    grp = df["group"].astype(str).to_numpy()
    probs = {sid: e.prob_wrong(df, H, n_hash) for sid, e in ests.items()}
    for sid, p in probs.items():
        thr = np.quantile(p, 1 - budget)  # pooled budget: flag the least-confident 10% of words
        for g in sorted(np.unique(grp)):
            m = grp == g
            sl, ic = calibration(y[m], p[m])
            f = p[m] >= thr
            rows.append({**base, "estimator": sid, "group": g, "auroc": auroc(y[m], p[m]), "cal_slope": sl,
                         "cal_intercept": ic, "error_catch": f[y[m] == 1].mean() if (y[m] == 1).any() else np.nan,
                         "correct_flagged": f[y[m] == 0].mean() if (y[m] == 0).any() else np.nan,
                         "n_words": int(m.sum()), "n_errors": int(y[m].sum()), "n_speakers": len(np.unique(spk[m]))})
    R = pd.DataFrame(rows)
    for sid, g in R.groupby("estimator"):
        summ.append({**base, "estimator": sid, "worst_group_auroc": g.auroc.min(),
                     "worst_group": g.loc[g.auroc.idxmin(), "group"],
                     "intercept_range": g.cal_intercept.max() - g.cal_intercept.min(),
                     "catch_range": g.error_catch.max() - g.error_catch.min()})

    def worst(p, ix):
        vals = []
        for g in np.unique(grp[ix]):
            m = grp[ix] == g
            vals.append(auroc(y[ix][m], p[ix][m]))
        return np.nanmin(vals) if vals else np.nan
    comps = []
    for a, b in (("S6", "S2"), ("S7", "S2"), ("S6", "S3"), ("S7", "S3")):
        pt, lo, hi, _ = bootstrap_ci(lambda ix: worst(probs[a], ix) - worst(probs[b], ix), spk, nb, seed, strata=grp)
        comps.append({**base, "contrast": f"worst-group AUROC {a} - {b}", "value": pt, "ci_lo": lo, "ci_hi": hi})
    return R, pd.DataFrame(summ), pd.DataFrame(comps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("6", cfg, title="A fairer confidence estimate (RQ4)")
    sel = read_json(cfg.paths.probes / cfg.model_tag / cfg.corpus_set / "selection.json")
    layer, state = sel["layer"], sel["state"]
    nb, n_hash = cfg.probes["n_boot"], cfg.probes["n_hash"]
    budget = cfg.confidence["flag_budget"]
    internal = [c for c in cfg.corpora if c not in EXTERNAL]
    df = load_analysis(cfg, internal)
    df = df[df.group.notna()].reset_index(drop=True)
    dfm, H = attach_hidden(cfg, df, layer, state)
    devm = (dfm.split == "development").to_numpy()
    dev, Hd = dfm[devm].reset_index(drop=True), H[devm]
    conf, Hc = dfm[dfm.split == "confirmation"].reset_index(drop=True), H[(dfm.split == "confirmation").to_numpy()]
    calm = dev.spk.map(lambda s: hash_unit("calib", cfg.seed, s) < 0.2).to_numpy()
    if calm.all() or not calm.any():
        calm = dev.spk.isin(sorted(dev.spk.unique())[:1]).to_numpy()
    tr, cal = dev[~calm].reset_index(drop=True), dev[calm].reset_index(drop=True)
    assert not (set(tr.spk) & set(cal.spk)) and not (set(dev.spk) & set(conf.spk))
    rep.add("Data", f"train {len(tr)} words / {tr.spk.nunique()} speakers; calibration {len(cal)} / {cal.spk.nunique()}; "
            f"confirmation {len(conf)} / {conf.spk.nunique()}. Hidden state: layer {layer} ({state}).")
    rep.deviation("Calibrators (Platt) for S2-S7 are fitted on a held-out 20% of development speakers; the "
                  "estimators are trained on the other 80%. The plan says only 'calibrated on development speakers'.")

    # ---------------- F1 / F2
    assert_no_external(tr, "training")
    assert_no_external(cal, "calibration")
    rep.check("F1 no external corpus in training or calibration loaders", True,
              f"asserted by corpus name; training corpora {sorted(tr.corpus.unique())}")
    for fs in ("B-out", "probe", "probe+B-out"):
        _, _, names = build_features(tr.head(5), fs, Hd[:5] if fs != "B-out" else None, n_hash)
        assert not (FORBIDDEN & set(names))
    rep.check("F2 feature matrices contain no group or speaker columns", True, "asserted by column name")

    ests, l2 = train_estimators(cfg, tr, Hd[~calm], cal, Hd[calm])

    # ---------------- F3: one merged group -> S6 == S4
    X, hid, _ = build_features(tr, "probe", Hd[~calm], n_hash)
    y = tr.y.to_numpy()
    f6m, _ = fit_group_dro(X, hid, y, np.zeros(len(y)), l2, cfg.confidence["dro_step"],
                           cfg.confidence["dro_outer_iters"], cfg.confidence["dro_inner_iters"], n_hash)
    f4 = fit_logreg(X, y, train_weights(y, None, False), l2, max_iter=cfg.probes["max_iter"] * 5)
    Xc, hidc, _ = build_features(conf, "probe", Hc, n_hash)
    s6, s4 = f6m.decision(Xc, hidc), f4.decision(Xc, hidc)
    da = abs(auroc(conf.y.to_numpy(), s6) - auroc(conf.y.to_numpy(), s4))
    corr = np.corrcoef(s6, s4)[0, 1]
    rep.check("F3 S6 with groups merged reproduces S4", (da < 1e-3) and (corr > 0.999),
              f"|dAUROC|={da:.2e}, score correlation={corr:.6f}")

    # ---------------- evaluation on internal confirmation speakers
    base = {"model": cfg.model, "eval": "confirmation", "train": cfg.corpus_set}
    R, S, Cmp = per_group_eval(ests, conf, Hc, n_hash, budget, base, nb, cfg.seed)
    allR, allS, allC = [R], [S], [Cmp]

    # ---------------- leave one group out (corpora with >= 3 groups)
    for corpus in internal:
        gs = sorted(dfm[dfm.corpus == corpus].group.unique())
        if len(gs) < 3:
            continue
        for g in gs:
            mtr = devm & (dfm.corpus == corpus).to_numpy() & (dfm.group != g).to_numpy()
            mte = (dfm.split == "confirmation").to_numpy() & (dfm.corpus == corpus).to_numpy() & (dfm.group == g).to_numpy()
            d_tr = dfm[mtr].reset_index(drop=True)
            cm = d_tr.spk.map(lambda s: hash_unit("calib", cfg.seed, s) < 0.2).to_numpy()
            e_g, _ = train_estimators(cfg, d_tr[~cm].reset_index(drop=True), H[mtr][~cm],
                                      d_tr[cm].reset_index(drop=True), H[mtr][cm], l2_probe=l2)
            d_te = dfm[mte].reset_index(drop=True)
            r, s, c = per_group_eval(e_g, d_te, H[mte], n_hash, budget,
                                     {"model": cfg.model, "eval": f"LOGO:{corpus}:{g}", "train": f"{corpus} minus {g}"},
                                     nb, cfg.seed)
            allR.append(r)
            allS.append(s)

    # ---------------- external corpora, applied unchanged
    for ext in cfg.confidence.get("external_corpora", []):
        try:
            de = load_analysis(cfg, [ext], scheme=EXTERNAL_SCHEME.get(ext, cfg.group_scheme))
        except FileNotFoundError as e:
            rep.add(f"External: {ext}", f"not evaluated: {e}")
            continue
        de = de[de.group.notna()].reset_index(drop=True)
        dem, He = attach_hidden(cfg, de, layer, state)
        r, s, c = per_group_eval(ests, dem, He, n_hash, budget, {"model": cfg.model, "eval": f"external:{ext}",
                                                                 "train": cfg.corpus_set}, nb, cfg.seed)
        allR.append(r)
        allS.append(s)
        allC.append(c)

    R, S, Cmp = pd.concat(allR), pd.concat(allS), pd.concat(allC)
    write_table(R, rep.dir / "per_group_metrics")
    write_table(S, rep.dir / "summaries")
    write_table(Cmp, rep.dir / "contrasts")
    rep.add_table("Summaries (worst-group AUROC, calibration-intercept range, error-catch range)", S.round(4))
    rep.add_table("Paired speaker-clustered bootstrap contrasts", Cmp.round(4))
    rep.add_table("Per-group metrics", R.round(4))
    if not cfg.confidence.get("external_corpora"):
        rep.add("Primary outcome RQ4", "Not computed: no external corpora configured (Fair-Speech, EdAcc, CORAAL "
                "are required for the primary outcome).")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
