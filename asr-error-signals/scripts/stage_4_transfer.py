#!/usr/bin/env python
"""Stage 4 (RQ2): cross-group transfer, noise/rotation decomposition, geometry, shift,
distance; parallel-text and random-group controls; D1-D3."""
from __future__ import annotations

import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from aes.acts.store import load_enc_mid  # noqa: E402
from aes.config import depth_layers, load_config  # noqa: E402
from aes.data.manifest import PARALLEL  # noqa: E402
from aes.io import hash_unit, read_json, write_json, write_table  # noqa: E402
from aes.probes.data import attach_hidden, load_analysis, stored_layers  # noqa: E402
from aes.probes.protocol import ProbeTrainer, metric_rows  # noqa: E402
from aes.probes.transfer import (centroid_distance, cosine, decomposition_rows, diff_of_means,  # noqa: E402
                                 equalized_training_sets, shift_rows, transfer_bootstrap)
from aes.runlog import Report, seed_everything  # noqa: E402


def run_transfer(cfg, trainer, dev, conf, Hd, Hc, groups, feature_set, base, nb, seed, geometry=True,
                 shift=True, l2_fixed=None):
    """Train one probe per group on equalized dev sets; test on every group's confirmation set."""
    eq, n_w, n_c = equalized_training_sets(dev, groups, seed)
    need_h = feature_set.startswith("probe")
    fits, scores, oofs = {}, {}, {}
    tests = {g: conf[conf.group == g].reset_index(drop=True) for g in groups}
    Ht = {g: Hc[(conf.group == g).to_numpy()] for g in groups} if need_h else {g: None for g in groups}
    for gi in groups:
        tr = dev.iloc[eq[gi]].reset_index(drop=True)
        Htr = Hd[eq[gi]] if need_h else None
        f = trainer.fit(tr, feature_set, Htr, l2=l2_fixed)
        fits[gi] = (f, tr, Htr)
        for gj in groups:
            assert not (set(tr.spk) & set(tests[gj].spk)), "C1 violated in transfer"
            scores[(gi, gj)] = trainer.score(f, tests[gj], Ht[gj])
        if shift:
            oofs[gi] = trainer.oof_scores(tr, feature_set, Htr, f.l2)
    T, dist = transfer_bootstrap(scores, tests, groups, nb, seed)
    rows = decomposition_rows(T, dist, groups, {**base, "feature_set": feature_set})
    geo, shf = [], []
    if geometry and need_h:
        for gi in groups:
            for gj in groups:
                if gi >= gj:
                    continue
                fi, tri, Hi = fits[gi]
                fj, trj, Hj = fits[gj]
                geo.append({**base, "feature_set": feature_set, "train_group": gi, "test_group": gj,
                            "metric": "cos_weights", "value": cosine(fi.fit.w_raw, fj.fit.w_raw)})
                geo.append({**base, "feature_set": feature_set, "train_group": gi, "test_group": gj,
                            "metric": "cos_diff_means",
                            "value": cosine(diff_of_means(Hi, tri.y.to_numpy()), diff_of_means(Hj, trj.y.to_numpy()))})
    if shift:
        for gi in groups:
            fi, tri, _ = fits[gi]
            for gj in groups:
                # 200 held-out words of group j's development speakers, outside probe i's training rows
                pool = dev[(dev.group == gj)].index.difference(dev.index[eq[gi]])
                pool = sorted(pool, key=lambda r: hash_unit("refit", seed, gi, gj, r))[: cfg.transfer["intercept_refit_words"]]
                sj_dev = yj_dev = None
                if pool:
                    sub = dev.loc[pool]
                    Hs = Hd[np.asarray(pool)] if need_h else None
                    sj_dev = trainer.score(fi, sub, Hs)
                    yj_dev = sub.y.to_numpy()
                shf += shift_rows(fi, oofs[gi], tri.y.to_numpy(), scores[(gi, gj)], tests[gj].y.to_numpy(), sj_dev,
                                  yj_dev, cfg.transfer["flag_rate"],
                                  {**base, "feature_set": feature_set, "train_group": gi, "test_group": gj})
    return {"T": T, "dist": dist, "rows": rows, "geo": geo, "shift": shf, "fits": fits, "n_w": n_w, "n_c": n_c,
            "eq": eq}


def split_half_ceiling(cfg, trainer, dev, Hd, g, l2, n_rep, seed):
    """Mean cosine between probes trained on disjoint halves of one group's dev speakers."""
    d = dev[dev.group == g]
    Hg = Hd[(dev.group == g).to_numpy()]
    spk = np.array(sorted(d.spk.unique()))
    if len(spk) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    cw, cd = [], []
    for _ in range(n_rep):
        perm = rng.permutation(spk)
        h1 = set(perm[: len(spk) // 2])
        m = d.spk.isin(h1).to_numpy()
        if d.y[m].nunique() < 2 or d.y[~m].nunique() < 2:
            continue
        f1 = trainer.fit(d[m], "probe", Hg[m], l2=l2)
        f2 = trainer.fit(d[~m], "probe", Hg[~m], l2=l2)
        cw.append(cosine(f1.fit.w_raw, f2.fit.w_raw))
        cd.append(cosine(diff_of_means(Hg[m], d.y.to_numpy()[m]), diff_of_means(Hg[~m], d.y.to_numpy()[~m])))
    return (float(np.mean(cw)) if cw else float("nan")), (float(np.mean(cd)) if cd else float("nan"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("4", cfg, title="Cross-group transfer (RQ2)")
    out = cfg.paths.probes / cfg.model_tag / cfg.corpus_set
    sel = read_json(out / "selection.json")
    trainer = ProbeTrainer(cfg)
    nb = cfg.probes["n_boot"]
    tc = cfg.transfer
    df = load_analysis(cfg)
    df = df[df.split.isin(["development", "confirmation"]) & df.group.notna()].reset_index(drop=True)
    groups = sorted(df.group.unique())
    if len(groups) < 2:
        rep.check("at least two groups", False, f"groups: {groups}")
        return rep.finish()
    primary = sel.get("score_for_downstream", "probe")
    rep.add("Setup", f"Groups: {groups}. Primary score from Stage 3 gate G1: **{primary}**. Chosen layer "
            f"{sel['layer']} ({sel['state']}).")
    state = sel["state"]
    stored = stored_layers(cfg, "fixed").get(state, [])
    # the plan's seven depths (+ chosen layer), even when acts.all_layers stored every layer
    plan_layers = set(depth_layers(cfg, max(stored))) if stored else set()
    layers = sorted((set(stored) & plan_layers) | {sel["layer"]})
    all_rows, geo_rows, shift_rows_, T_store = [], [], [], {}
    low = {}
    for g in groups:
        n_err = int(((df.split == "development") & (df.group == g) & (df.y == 1)).sum())
        low[g] = n_err < tc["low_power_errors"]
    rep.add("Power", "; ".join(f"{g}: {'LOW-POWERED' if v else 'ok'}" for g, v in low.items())
            + f" (threshold {tc['low_power_errors']} wrong development words)")

    d1_ok = True
    main_res = None
    for layer in layers:
        dfm, H = attach_hidden(cfg, df, layer, state, "fixed")
        dm = (dfm.split == "development").to_numpy()
        dev, conf, Hd, Hc = dfm[dm].reset_index(drop=True), dfm[~dm].reset_index(drop=True), H[dm], H[~dm]
        fsets = ["probe"] + (["B-out"] if layer == sel["layer"] else [])
        for fs in fsets:
            base = {"model": cfg.model, "corpus": cfg.corpus_set, "layer": layer, "state": state,
                    "analysis": "main", "primary": fs == primary and layer == sel["layer"]}
            try:
                res = run_transfer(cfg, trainer, dev, conf, Hd, Hc, groups, fs, base, nb, cfg.seed,
                                   geometry=True, shift=(layer == sel["layer"]))
            except AssertionError as e:
                d1_ok = False
                rep.check(f"D1 equal training sizes (layer {layer}, {fs})", False, str(e))
                continue
            all_rows += res["rows"]
            geo_rows += res["geo"]
            shift_rows_ += res["shift"]
            T_store[(layer, fs)] = res["T"]
            if layer == sel["layer"] and fs == "probe":
                main_res = (res, dev, conf, Hd, Hc, dfm, H)
            print(f"[4] layer {layer} {fs}: T=\n{np.round(res['T'], 4)}", flush=True)
    rep.check("D1 training-set sizes equal across groups", d1_ok,
              f"asserted in code; per group: {main_res[0]['n_w'] if main_res else '?'} wrong + "
              f"{main_res[0]['n_c'] if main_res else '?'} correct words")
    if main_res is None:
        return rep.finish()
    res, dev, conf, Hd, Hc, dfm, H = main_res

    # ---- split-half ceiling at the chosen layer
    for g in groups:
        l2g = res["fits"][g][0].l2
        cw, cd = split_half_ceiling(cfg, trainer, dev, Hd, g, l2g, tc["n_split_half"], cfg.seed)
        geo_rows += [{"model": cfg.model, "corpus": cfg.corpus_set, "layer": sel["layer"], "state": state,
                      "feature_set": "probe", "train_group": g, "test_group": g, "metric": m, "value": v}
                     for m, v in (("split_half_cos_weights", cw), ("split_half_cos_diff_means", cd))]

    # ---- D2: Stage-3 code path on group i's equalized data reproduces T[i,i]
    d2 = []
    for a, g in enumerate(groups):
        tr = dev.iloc[res["eq"][g]].reset_index(drop=True)
        te_m = (conf.group == g).to_numpy()
        te = conf[te_m].reset_index(drop=True)
        f, s = trainer.fit_score(tr, te, "probe", Hd[res["eq"][g]], Hc[te_m], group_balanced=False, what="D2")
        mr = metric_rows({}, te.y.to_numpy(), s, te.spk.to_numpy(), None, nb, cfg.seed)
        a3 = [r for r in mr if r["metric"] == "auroc"][0]
        Tii = res["T"][a, a]
        lo, hi = np.quantile(res["dist"][:, a, a][~np.isnan(res["dist"][:, a, a])], [0.025, 0.975])
        d2.append((g, a3["value"], Tii, lo <= a3["value"] <= hi))
    rep.check("D2 T[i,i] agrees with the Stage 3 per-group AUROC (same data)", all(x[3] for x in d2),
              "; ".join(f"{g}: stage3-path={v:.4f} T_ii={t:.4f}" for g, v, t, _ in d2))

    # ---- distance (exploratory)
    dist_rows = []
    E_parts, ids = [], []
    for c in cfg.corpora:
        ix, E = load_enc_mid(cfg.paths.acts, cfg.model_tag, c)
        if len(ix):
            ids.append(ix)
            E_parts.append(E)
    if E_parts:
        ix = pd.concat(ids, ignore_index=True)
        E = np.concatenate(E_parts, 0)
        um = dfm.drop_duplicates("utt_id").set_index("utt_id")
        ix = ix.join(um[["group", "split"]], on="utt_id")
        keep = (ix.split == "development").to_numpy() & ix.group.notna().to_numpy()
        Eg, gg = E[keep], ix.group.to_numpy()[keep]
        dr = pd.DataFrame(all_rows)
        dr = dr[(dr.layer == sel["layer"]) & (dr.feature_set == "probe")]
        for gi in groups:
            for gj in groups:
                if gi == gj:
                    continue
                dd = centroid_distance(Eg, gg, gi, gj)
                N = dr[(dr.train_group == gi) & (dr.test_group == gj) & (dr.metric == "noise_N")].value.iloc[0]
                R = dr[(dr.train_group == gi) & (dr.test_group == gj) & (dr.metric == "rotation_R")].value.iloc[0]
                dist_rows.append({"train_group": gi, "test_group": gj, "distance": dd, "noise_N": N, "rotation_R": R})
        dist_df = pd.DataFrame(dist_rows)
        if len(dist_df) >= 3:
            rN = spearmanr(dist_df.distance, dist_df.noise_N).statistic
            rR = spearmanr(dist_df.distance, dist_df.rotation_R).statistic
        else:
            rN = rR = float("nan")
        write_table(dist_df, rep.dir / "distance")
        rep.add_table("Distance (exploratory): middle-encoder-layer centroid distance vs N and R", dist_df.round(4),
                      note=f"Spearman rho with N = {rN:.3f}, with R = {rR:.3f} ({len(dist_df)} ordered pairs; "
                           "NaN if fewer than 3).")

    # ---- controls: parallel text
    if set(cfg.corpora) & PARALLEL:
        rep.deviation("Parallel-text control: test items are sentences read by confirmation speakers of both groups "
                      "AND in sentence hash-half B; training uses only half-A sentences. Excluding all shared "
                      "sentences from training is impossible in ARCTIC-style corpora where everyone reads everything.")
        for gi in groups:
            for gj in groups:
                if gi >= gj:
                    continue
                # Shared sentences in hash-half B are test items; training uses only half-A sentences,
                # because in ARCTIC-style corpora every speaker reads every sentence.
                half_b = lambda s: hash_unit("sent-half", cfg.seed, s) >= 0.5  # noqa: E731
                sc = {s for s in set(conf[conf.group == gi].sentence_id) & set(conf[conf.group == gj].sentence_id)
                      if half_b(s)}
                if not sc:
                    continue
                dm2 = ~dev.sentence_id.map(half_b).to_numpy()
                cm2 = conf.sentence_id.isin(sc).to_numpy() & conf.group.isin([gi, gj]).to_numpy()
                try:
                    r2 = run_transfer(cfg, trainer, dev[dm2].reset_index(drop=True), conf[cm2].reset_index(drop=True),
                                      Hd[dm2], Hc[cm2], [gi, gj], "probe",
                                      {"model": cfg.model, "corpus": cfg.corpus_set, "layer": sel["layer"],
                                       "state": state, "analysis": "parallel_text"}, nb, cfg.seed,
                                      geometry=False, shift=False)
                    all_rows += r2["rows"]
                except (AssertionError, ValueError) as e:
                    rep.add("Parallel-text control", f"{gi}/{gj}: not run: {e}")

    # ---- controls: random groups (D3)
    d3_ok = True
    for rep_i in range(tc["random_group_reps"]):
        rng = np.random.default_rng(cfg.seed + 100 + rep_i)
        spk_group = dfm.drop_duplicates("spk").set_index("spk")[["group", "split"]]
        newmap = {}
        for split in ("development", "confirmation"):
            s = spk_group[spk_group.split == split]
            newmap.update(dict(zip(s.index, rng.permutation(s.group.to_numpy()))))
        dev_r = dev.assign(group=dev.spk.map(newmap))
        conf_r = conf.assign(group=conf.spk.map(newmap))
        try:
            r3 = run_transfer(cfg, trainer, dev_r, conf_r, Hd, Hc, groups, "probe",
                              {"model": cfg.model, "corpus": cfg.corpus_set, "layer": sel["layer"], "state": state,
                               "analysis": f"random_groups_{rep_i}"}, nb, cfg.seed, geometry=False, shift=False)
        except (AssertionError, ValueError) as e:
            rep.check("D3 random-groups control", False, str(e))
            d3_ok = False
            continue
        all_rows += r3["rows"]
        rr = pd.DataFrame(r3["rows"])
        nr = rr[rr.metric.isin(["noise_N", "rotation_R"])]
        inc = ((nr.ci_lo <= 0) & (nr.ci_hi >= 0)).all()
        d3_ok &= bool(inc)
        rep.add_table(f"Random-groups control {rep_i}", nr[["train_group", "test_group", "metric", "value", "ci_lo",
                                                            "ci_hi"]].round(4))
    rep.check("D3 random-groups N and R intervals include zero", d3_ok, "see random-groups tables")

    # ---- outputs
    tr = pd.DataFrame(all_rows)
    write_table(tr, rep.dir / "transfer_metrics")
    write_table(tr, out / "transfer_metrics")
    geo = pd.DataFrame(geo_rows)
    write_table(geo, rep.dir / "geometry")
    sh = pd.DataFrame(shift_rows_)
    write_table(sh, rep.dir / "shift")
    mainv = tr[(tr.analysis == "main") & (tr.layer == sel["layer"])]
    rep.add_table("Transfer, noise and rotation at the chosen layer", mainv[["feature_set", "train_group", "test_group",
                  "metric", "value", "ci_lo", "ci_hi"]].round(4))
    if len(geo):
        rep.add_table("Geometry (cosines; split-half ceiling)", geo[["layer", "train_group", "test_group", "metric",
                                                                      "value"]].round(4))
    if len(sh):
        rep.add_table("Shift at the chosen layer", sh[["feature_set", "train_group", "test_group", "metric",
                                                       "value"]].round(4))
    for (layer, fs), T in T_store.items():
        fig, ax = plt.subplots(figsize=(1.2 + 0.6 * len(groups), 1 + 0.6 * len(groups)))
        im = ax.imshow(T, vmin=0.5, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=45, ha="right")
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels(groups)
        ax.set_xlabel("test group")
        ax.set_ylabel("train group")
        for a in range(len(groups)):
            for b in range(len(groups)):
                ax.text(b, a, f"{T[a, b]:.3f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im)
        ax.set_title(f"{cfg.model_tag} L{layer} {fs}")
        fig.tight_layout()
        fig.savefig(rep.dir / f"T_heatmap_L{layer:02d}_{fs}.png", dpi=150)
        fig.savefig(rep.dir / f"T_heatmap_L{layer:02d}_{fs}.pdf")
        plt.close(fig)
    pv = mainv[mainv.feature_set == "probe"]
    mN = pv[pv.metric == "noise_N"].value.abs().mean()
    mR = pv[pv.metric == "rotation_R"].value.abs().mean()
    msh = sh[(sh.metric == "cal_intercept") & (sh.train_group != sh.test_group)].value.abs().mean() if len(sh) else np.nan
    rep.add("Which component dominates (auto-generated; human to interpret)",
            f"For {cfg.model_tag}: mean |N| = {mN:.4f} AUROC, mean |R| = {mR:.4f} AUROC over cross-group pairs; mean "
            f"|calibration intercept| under transfer = {msh:.4f} logits (shift is on a different scale from N and R, "
            "so compare it against the within-group intercept rather than against N or R).")
    write_json({"groups": groups, "low_powered": low, "layer": sel["layer"], "state": state}, rep.dir / "summary.json")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
