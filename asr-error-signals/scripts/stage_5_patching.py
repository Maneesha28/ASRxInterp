#!/usr/bin/env python
"""Stage 5 (RQ3): speaker-contrast patching and error regimes. Whisper models only.

  --step forced    5.1 canonical sequences + forced-prefix labels (GPU)
  --step pairs     5.2 error instances, pairs, placebo sources
  --step patch     5.3 patching (GPU; sharded by --shard over pair chunks)
  --step heads     5.3 head-level patching on the top layers chosen on development pairs (GPU)
  --step regimes   5.4 error regimes and pronunciation-label validation (CPU)
  --step report    acceptance tests E1-E4, gate G2, restoration maps
  --step all       everything in order
"""
from __future__ import annotations

import argparse
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aes.config import load_config  # noqa: E402
from aes.data.builders import l2arctic_annotation_path  # noqa: E402
from aes.data.groups import assign_groups  # noqa: E402
from aes.data.manifest import load_manifests  # noqa: E402
from aes.decode.driver import load_stage1, make_runner  # noqa: E402
from aes.io import read_json, write_json, write_parquet, write_table  # noqa: E402
from aes.patching.canonical import canonical_sequences, forced_prefix_table, free_error_flags  # noqa: E402
from aes.patching.engine import PairPatcher  # noqa: E402
from aes.patching.pairs import assign_placebos, mine_pairs  # noqa: E402
from aes.patching.regimes import add_prior_support, classify, map_annotation_to_ref, parse_l2arctic_textgrid  # noqa: E402
from aes.runlog import EXIT_OK, Report, seed_everything  # noqa: E402
from aes.stats.bootstrap import bootstrap_ci  # noqa: E402
from aes.stats.mixed import mixed_linear  # noqa: E402


def pdir(cfg):
    """One folder per pair subset, so the pilot's G2 subset (200 dev pairs) and a full run
    (patching.subset: full) never reuse each other's pairs or finished shards."""
    d = cfg.paths.patching / cfg.model_tag / cfg.corpus_set / str(cfg.patching.get("subset") or "full")
    d.mkdir(parents=True, exist_ok=True)
    return d


def manifest(cfg):
    man = load_manifests(cfg.paths, cfg.corpora)
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    man["group"] = assign_groups(man, cfg.group_scheme)
    return man


# ------------------------------------------------------------------ 5.1
def step_forced(cfg, rep):
    out = pdir(cfg)
    if (out / "forced_prefix.parquet").exists():
        print("[5] forced-prefix table exists; skipping")
        return
    words, _, utts, _ = load_stage1(cfg)
    man = manifest(cfg)
    utts = utts.merge(man[["utt_id", "spk", "split", "group", "sentence_id", "audio_path", "start_s", "end_s"]],
                      on="utt_id", how="left")
    canon = canonical_sequences(utts)
    write_json({k: v for k, v in canon.items()}, out / "canonical.json")
    runner = make_runner(cfg)
    by_sent = {sid: g for sid, g in utts[utts.sentence_id.isin(canon)].groupby("sentence_id")}
    fp = forced_prefix_table(runner, by_sent, canon, cfg.patching["right_min_prob"], cfg.batch_size)
    fp["free_error"] = free_error_flags(fp, words).to_numpy()
    write_parquet(fp, out / "forced_prefix.parquet")


# ------------------------------------------------------------------ 5.2
def step_pairs(cfg, rep):
    out = pdir(cfg)
    fp = pd.read_parquet(out / "forced_prefix.parquet")
    canon = {k: v for k, v in read_json(out / "canonical.json").items()}
    refj = read_json(cfg.paths.words / cfg.model_tag / f"reference_group_{cfg.corpus_set}_{cfg.group_scheme}.json")
    pc = cfg.patching
    inst, P = mine_pairs(fp, refj["reference_group"], cfg.seed, pc["max_instances"], pc["sources_per_side"],
                         pc["only_free_decoding_errors"])
    P = assign_placebos(P, fp, canon, cfg.seed)
    if pc.get("subset") == "g2" and len(P):
        dev = P[P.split == "development"]
        P = dev.sort_values("pair_id").head(pc["g2_dev_pairs"]) if len(dev) else dev
        rep.add("Pair subset", f"Pilot G2 subset: {len(P)} development pairs (patching.subset = g2).")
    write_parquet(inst, out / "instances.parquet")
    write_parquet(P, out / "pairs.parquet")


# ------------------------------------------------------------------ 5.3
def load_probe(cfg):
    p = cfg.paths.probes / cfg.model_tag / cfg.corpus_set / "probe_main.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {"w": z["w"], "b": float(z["b"]), "mean": z["mean"], "std": z["std"], "layer": int(z["layer"]),
            "state": str(z["state"])}


def run_pairs(cfg, P, mode, head_layers, shard_name, fp32=False):
    out = pdir(cfg) / mode
    out.mkdir(exist_ok=True)
    f_res, f_chk = out / f"{shard_name}.parquet", out / f"{shard_name}_checks.parquet"
    if f_res.exists() and not fp32:
        print(f"[5] {mode} {shard_name}: done, skipping")
        return
    runner = make_runner(cfg)
    pat = PairPatcher(runner, load_probe(cfg), fp32=fp32)
    man = manifest(cfg).set_index("utt_id")
    canon = read_json(pdir(cfg) / "canonical.json")
    res, chk = [], []
    t0 = time.time()
    P = P.sort_values(["sentence_id", "utt_B"])
    for i, pr in enumerate(P.to_dict("records")):
        rec = lambda u: {**man.loc[u].to_dict(), "utt_id": u}  # noqa: E731
        recP = rec(pr["utt_P"]) if isinstance(pr.get("utt_P"), str) else None
        Cp = canon[pr["sentence_P"]] if recP is not None else None
        r, c = pat.process(pr, rec(pr["utt_A"]), rec(pr["utt_B"]), recP, canon[pr["sentence_id"]], Cp, mode=mode,
                           head_layers=head_layers, seed=cfg.seed)
        for x in r:
            x.update({"split": pr["split"], "pair_type": pr["pair_type"], "group_B": pr["group_B"],
                      "group_A": pr["group_A"], "spk_B": pr["spk_B"], "source_side": pr["source_side"]})
        res += r
        chk.append(c)
        if i % 20 == 0:
            el = time.time() - t0
            print(f"[5] {mode} {shard_name}: {i + 1}/{len(P)} pairs, {(i + 1) / max(el, 1e-9):.2f} pairs/s", flush=True)
    if fp32:
        return pd.DataFrame(res), pd.DataFrame(chk)
    write_parquet(pd.DataFrame(chk), f_chk)
    write_parquet(pd.DataFrame(res), f_res)


def step_patch(cfg, rep, shard):
    P = pd.read_parquet(pdir(cfg) / "pairs.parquet")
    n = cfg.patching.get("pairs_per_shard", 500)
    chunks = [P.iloc[i:i + n] for i in range(0, len(P), n)]
    todo = range(len(chunks)) if shard == "all" else [int(shard)]
    for i in todo:
        if i < len(chunks):
            run_pairs(cfg, chunks[i], "main", None, f"shard_{i:04d}")


def load_results(cfg, mode):
    d = pdir(cfg) / mode
    R = [pd.read_parquet(f) for f in sorted(d.glob("shard_*.parquet")) if not f.name.endswith("_checks.parquet")]
    C = [pd.read_parquet(f) for f in sorted(d.glob("shard_*_checks.parquet"))]
    if not R:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(R, ignore_index=True), pd.concat(C, ignore_index=True)


def peak_layers(R, min_gap, k):
    d = R[(R.split == "development") & (R.row_kind == "single") & (R.comp == "cross") & (R.gap >= min_gap)]
    m = d.groupby("layer").restoration.mean().sort_values(ascending=False)
    return [int(x) for x in m.index[:k]]


def step_heads(cfg, rep, shard):
    R, _ = load_results(cfg, "main")
    if R.empty:
        return
    layers = peak_layers(R, cfg.patching["min_gap"], cfg.patching["n_heads_layers"])
    write_json({"head_layers": layers}, pdir(cfg) / "head_layers.json")
    P = pd.read_parquet(pdir(cfg) / "pairs.parquet")
    n = cfg.patching.get("pairs_per_shard", 500)
    chunks = [P.iloc[i:i + n] for i in range(0, len(P), n)]
    todo = range(len(chunks)) if shard == "all" else [int(shard)]
    for i in todo:
        if i < len(chunks):
            run_pairs(cfg, chunks[i], "heads", layers, f"shard_{i:04d}")


# ------------------------------------------------------------------ 5.4
def step_regimes(cfg, rep):
    words, _, utts, _ = load_stage1(cfg)
    man = manifest(cfg)
    w = words.merge(man[["utt_id", "spk", "split", "group", "has_phone_annotation", "audio_path"]], on="utt_id")
    w = add_prior_support(w)
    out = pdir(cfg)
    subs = w[(w.error_type == "sub")].copy()
    if "prior_support_sil" not in subs:
        rep.add("Error regimes", "No ablation columns in the word table; skipped.")
        return
    rows, sens = [], []
    for abl in ("sil", "avg"):
        med = subs[subs.split == "development"][f"audio_dep_{abl}"].median()
        subs[f"regime_{abl}"] = classify(subs, abl, med)
        for q in (0.25, 0.5, 0.75):
            cut = subs[subs.split == "development"][f"audio_dep_{abl}"].quantile(q)
            for sc in (-1.0, 0.0, 1.0):
                lab = classify(subs, abl, cut, sc)
                for g, gg in subs.assign(lab=lab).groupby("group"):
                    sens.append({"ablation": abl, "audio_dep_quantile": q, "support_cut": sc, "group": g,
                                 "share_prior_completed": float((gg.lab == "prior-completed").mean()),
                                 "n_errors": len(gg)})
    agree = (subs.regime_sil == subs.regime_avg).mean()
    rep.add("Ablation agreement", f"silence vs average-audio regime labels agree on {agree:.3f} of "
            f"{len(subs)} substitution errors.")
    nb = cfg.probes["n_boot"]
    for g, gg in subs.groupby("group"):
        for abl in ("sil", "avg"):
            y = (gg[f"regime_{abl}"] == "prior-completed").to_numpy().astype(float)
            pt, lo, hi, _ = bootstrap_ci(lambda ix: y[ix].mean(), gg.spk.to_numpy(), nb, cfg.seed)
            rows.append({"group": g, "ablation": abl, "metric": "share_prior_completed", "value": pt, "ci_lo": lo,
                         "ci_hi": hi, "n_errors": len(gg), "n_speakers": gg.spk.nunique()})
        for reg, rr in gg.groupby("regime_sil"):
            rows.append({"group": g, "ablation": "sil", "metric": f"mean_conf_min[{reg}]", "value": rr.conf_min.mean(),
                         "n_errors": len(rr)})
    if "is_name" in subs and subs.is_name.any():
        for nm, gg in subs.groupby("is_name"):
            rows.append({"group": "all", "ablation": "sil", "metric": f"share_prior_completed[is_name={nm}]",
                         "value": float((gg.regime_sil == "prior-completed").mean()), "n_errors": len(gg)})
    reg = pd.DataFrame(rows)
    write_table(reg, rep.dir / "regimes_by_group")
    write_table(pd.DataFrame(sens), rep.dir / "regimes_sensitivity")
    write_parquet(subs, out / "regime_words.parquet")
    rep.add_table("Error regimes by group (substitutions)", reg.round(4))
    # continuous distributions
    desc = subs.groupby("group")[["prior_support_sil", "prior_support_avg", "audio_dep_sil", "audio_dep_avg"]] \
        .describe().T.reset_index()
    write_table(desc, rep.dir / "regimes_continuous")

    # validation with pronunciation labels (L2-ARCTIC annotated subset)
    ann = subs[subs.has_phone_annotation.fillna(False)]
    if len(ann):
        dev_flags = []
        refn = utts.set_index("utt_id").ref_norm
        cache = {}
        n_tg_fail = 0
        for r in ann.itertuples():
            if r.utt_id not in cache:
                try:
                    tg = parse_l2arctic_textgrid(l2arctic_annotation_path(r.audio_path))
                    cache[r.utt_id] = map_annotation_to_ref(tg, refn.loc[r.utt_id].split())
                except Exception as e:  # noqa: BLE001
                    cache[r.utt_id] = {}
                    n_tg_fail += 1
                    if n_tg_fail <= 5:
                        print(f"[5] TextGrid parse failed for {r.utt_id}: {e}")
            dev_flags.append(cache[r.utt_id].get(int(r.ref_idx)))
        if n_tg_fail:
            print(f"[5] TextGrid parse failed for {n_tg_fail} utterances (first 5 shown)")
            rep.add("Annotation files", f"{n_tg_fail} annotated utterances could not be read and were left out.")
        ann = ann.assign(deviant=dev_flags).dropna(subset=["deviant"])
        ann["deviant"] = ann.deviant.astype(int)
        vals = []
        for abl in ("sil", "avg"):
            d = ann.dropna(subset=[f"prior_support_{abl}"])
            if d.deviant.nunique() == 2 and d.spk.nunique() >= 2:
                try:
                    mm = mixed_linear(d.rename(columns={f"prior_support_{abl}": "ps"}), "ps ~ deviant", "spk")
                    mm["ablation"] = abl
                    vals.append(mm)
                except Exception as e:  # noqa: BLE001
                    rep.add(f"Pronunciation validation ({abl})", f"mixed model failed: {e}")
        if vals:
            v = pd.concat(vals)
            write_table(v, rep.dir / "pronunciation_validation")
            rep.add_table("Pronunciation-label validation: prior_support ~ deviant + (1|speaker) "
                          "(hypothesis: canonical > deviant, i.e. negative 'deviant' coefficient). "
                          "If converged is False for mixedlm, read the ols_cluster rows.", v.round(4),
                          note=f"{len(ann)} wrong words on annotated utterances; "
                               f"{int(ann.deviant.sum())} deviant, {int((1 - ann.deviant).sum())} canonical.")
    else:
        rep.add("Pronunciation-label validation", "No annotated substitution errors available.")


# ------------------------------------------------------------------ report
def boot_mean(df, col, nb, seed):
    if df.empty:
        return float("nan"), float("nan"), float("nan")
    v = df[col].to_numpy()
    pt, lo, hi, _ = bootstrap_ci(lambda ix: np.nanmean(v[ix]), df.spk_B.to_numpy(), nb, seed)
    return pt, lo, hi


def step_report(cfg, rep):
    out = pdir(cfg)
    nb = cfg.probes["n_boot"]
    pc = cfg.patching
    fp = pd.read_parquet(out / "forced_prefix.parquet")
    P = pd.read_parquet(out / "pairs.parquet")
    # 5.1 overlap
    ov = pd.DataFrame({
        "forced_wrong": [int(fp.wrong.sum())], "free_error": [int(fp.free_error.sum())],
        "both": [int((fp.wrong & fp.free_error).sum())],
        "forced_wrong_also_free": [float((fp.wrong & fp.free_error).sum() / max(fp.wrong.sum(), 1))],
        "free_also_forced_wrong": [float((fp.wrong & fp.free_error).sum() / max(fp.free_error.sum(), 1))]})
    write_table(ov, rep.dir / "forced_vs_free_overlap")
    rep.add_table("Forced-prefix vs free-decoding errors", ov.round(4))
    rep.add("Pairs", f"{len(P)} pairs ({(P.split == 'development').sum() if len(P) else 0} dev); "
            + (P.groupby(['split', 'pair_type']).size().to_string() if len(P) else ""))
    R, C = load_results(cfg, "main")
    if R.empty:
        rep.check("patching results present", False, "no patch results")
        return
    incl = R[R.gap >= pc["min_gap"]]
    rep.add("Gap filter", f"min gap {pc['min_gap']} logits: {incl.pair_id.nunique()} of {R.pair_id.nunique()} "
            f"pairs included. Dev gap quantiles: "
            f"{R[R.split == 'development'].drop_duplicates('pair_id').gap.quantile([.1, .25, .5]).round(3).to_dict()}")
    fc = incl[incl.row_kind == "full_ceiling"]
    e1 = (fc.restoration - 1).abs()
    rep.check("E1 full-ceiling restoration = 1 within 0.01 on every pair", bool((e1 <= 0.01).all()),
              f"max |r-1| = {e1.max():.2e} over {len(fc)} included pairs (model dtype {C.dtype.iloc[0] if 'dtype' in C else '?'})")
    sp = R[R.row_kind == "self_patch"]
    e2 = sp.restoration.abs()
    rep.check("E2 self-patch restoration = 0 within 1e-4", bool((e2 <= 1e-4).all()),
              f"max |r| = {e2.max():.2e} over {len(sp)} pairs")
    rep.check("E4 hooks removed; unpatched rerun reproduces B's logits", bool((C.e4_maxdiff <= 1e-5).all()),
              f"max |dlogit| = {C.e4_maxdiff.max():.2e}; hook count asserted 0 after every pair")

    # restoration map
    maps = []
    for split in ("development", "confirmation"):
        for ptype in ("cross", "within", "all"):
            d = incl[(incl.split == split) & ((incl.pair_type == ptype) | (ptype == "all"))]
            for (kind, comp, layer), g in d[d.row_kind.isin(["single", "cum_lo", "cum_hi", "placebo_single",
                                                              "random_single", "pos_ceiling", "full_ceiling",
                                                              "placebo_pos_ceiling", "placebo_cum_lo",
                                                              "placebo_cum_hi"])].groupby(
                    ["row_kind", "comp", "layer"]):
                pt, lo, hi = boot_mean(g, "restoration", nb, cfg.seed)
                maps.append({"split": split, "pair_type": ptype, "row_kind": kind, "comp": comp, "layer": layer,
                             "mean_restoration": pt, "ci_lo": lo, "ci_hi": hi, "n_pairs": g.pair_id.nunique(),
                             "flip_rate": g.flip_to_c.mean(),
                             "mean_d_probe": g.d_probe.mean() if "d_probe" in g else np.nan})
            # cumulative rows: index by their varying end
            for kind, key in (("cum_lo", "layer_hi"), ("cum_hi", "layer_lo"), ("placebo_cum_lo", "layer_hi"),
                              ("placebo_cum_hi", "layer_lo")):
                for l, g in d[d.row_kind == kind].groupby(key):
                    pt, lo, hi = boot_mean(g, "restoration", nb, cfg.seed)
                    maps.append({"split": split, "pair_type": ptype, "row_kind": kind + "_by_l", "comp": "cross",
                                 "layer": l, "mean_restoration": pt, "ci_lo": lo, "ci_hi": hi,
                                 "n_pairs": g.pair_id.nunique(), "flip_rate": g.flip_to_c.mean()})
            rv = d[d.row_kind.isin(["reverse_single", "reverse_full"])]
            for (kind, layer), g in rv.groupby(["row_kind", "layer"]):
                pt, lo, hi = boot_mean(g, "destroyed", nb, cfg.seed)
                maps.append({"split": split, "pair_type": ptype, "row_kind": kind, "comp": "cross", "layer": layer,
                             "mean_restoration": pt, "ci_lo": lo, "ci_hi": hi, "n_pairs": g.pair_id.nunique(),
                             "metric": "destroyed"})
    M = pd.DataFrame(maps)
    write_table(M, rep.dir / "restoration_map")
    write_table(R, out / "patch_results_all")

    # E3 and G2 on development pairs
    dev = incl[incl.split == "development"]
    if not dev.empty:
        best = None
        cands = []
        for kind, pkind, key in (("single", "placebo_single", "layer"), ("cum_lo", "placebo_cum_lo", "layer_hi"),
                                 ("cum_hi", "placebo_cum_hi", "layer_lo")):
            a = dev[(dev.row_kind == kind) & (dev.comp == "cross")][["pair_id", "spk_B", key, "restoration"]]
            b = dev[dev.row_kind == pkind][["pair_id", key, "restoration"]].rename(columns={"restoration": "plc"})
            m = a.merge(b, on=["pair_id", key])
            m["diff"] = m.restoration - m.plc
            for l, g in m.groupby(key):
                cands.append((g["diff"].mean(), kind, int(l), g))
        if cands:
            best = max(cands, key=lambda x: x[0])
            _, kind, l, g = best
            pt, lo, hi, _ = bootstrap_ci(lambda ix: g["diff"].to_numpy()[ix].mean(), g.spk_B.to_numpy(), nb, cfg.seed)
            e1ok = all(r.passed for r in rep.results if r.name.startswith("E1"))
            e2ok = all(r.passed for r in rep.results if r.name.startswith("E2"))
            rep.check("G2 E1, E2 pass and best cross-attention restoration beats placebo (CI excludes 0)",
                      bool(e1ok and e2ok and lo > 0),
                      f"best = {kind} at layer {l}: restoration - placebo = {pt:.4f} [{lo:.4f}, {hi:.4f}], "
                      f"{g.pair_id.nunique()} dev pairs, {g.spk_B.nunique()} B speakers", kind="gate")
            pk = peak_layers(R, pc["min_gap"], 1)
            for ctrl in ("placebo_single", "random_single"):
                gg = dev[(dev.row_kind == ctrl) & (dev.layer == (pk[0] if pk else 0))]
                pt, lo, hi = boot_mean(gg, "restoration", nb, cfg.seed)
                rep.check(f"E3 {ctrl} mean restoration near zero (at peak layer {pk[0] if pk else '?'})",
                          bool(lo <= 0 <= hi) if not np.isnan(lo) else None,
                          f"mean {pt:.4f} [{lo:.4f}, {hi:.4f}]")

    # fp32 E1 sample
    if pc.get("e1_fp32_sample") and len(P):
        smp = P.sort_values("pair_id").head(pc["e1_fp32_sample"])
        r32, c32 = run_pairs(cfg, smp, "main", None, "fp32_sample", fp32=True)
        f32 = r32[(r32.row_kind == "full_ceiling") & (r32.gap >= pc["min_gap"])]
        rep.add("E1 in full precision (sample)", f"max |restoration - 1| = {(f32.restoration - 1).abs().max():.2e} "
                f"over {len(f32)} pairs")

    # figure: single-layer restoration by component (confirmation if present, else development)
    for split in ("development", "confirmation"):
        mm = M[(M.split == split) & (M.pair_type == "all") & (M.row_kind.isin(["single", "placebo_single",
                                                                                "random_single"]))]
        if mm.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for (kind, comp), g in mm.groupby(["row_kind", "comp"]):
            g = g.sort_values("layer")
            ax.errorbar(g.layer, g.mean_restoration, yerr=[g.mean_restoration - g.ci_lo, g.ci_hi - g.mean_restoration],
                        marker="o", capsize=2, label=f"{kind}:{comp}")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("decoder layer")
        ax.set_ylabel("restoration")
        ax.set_title(f"{cfg.model_tag} {split}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(rep.dir / f"restoration_map_{split}.png", dpi=150)
        fig.savefig(rep.dir / f"restoration_map_{split}.pdf")
        plt.close(fig)
    Hres, _ = load_results(cfg, "heads")
    if not Hres.empty:
        hi_ = Hres[(Hres.gap >= pc["min_gap"]) & Hres.row_kind.str.startswith("head_")]
        ht = hi_.groupby(["split", "layer", "row_kind"]).restoration.mean().reset_index()
        write_table(ht, rep.dir / "head_restoration")
        rep.add_table("Head-level restoration (mean)", ht.round(4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", default="all", choices=["forced", "pairs", "patch", "heads", "regimes", "report", "all"])
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    if cfg.family != "whisper":
        print("[5] Stage 5 runs on Whisper models only; nothing to do")
        return EXIT_OK
    rep = Report("5" if args.step in ("all", "report") else f"5_{args.step}", cfg,
                 title=f"Speaker-contrast patching and error regimes (RQ3) [{args.step}]")
    steps = ["forced", "pairs", "patch", "heads", "regimes", "report"] if args.step == "all" else [args.step]
    for s in steps:
        print(f"[5] step {s}", flush=True)
        if s == "forced":
            step_forced(cfg, rep)
        elif s == "pairs":
            step_pairs(cfg, rep)
        elif s == "patch":
            step_patch(cfg, rep, args.shard)
        elif s == "heads":
            step_heads(cfg, rep, args.shard)
        elif s == "regimes":
            step_regimes(cfg, rep)
        elif s == "report":
            step_report(cfg, rep)
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
