#!/usr/bin/env python
"""Cross-run comparison: one table per research question with one row per run (model),
built only from files the stages wrote. Missing pieces are shown as missing, never filled.

Writes $AES_OUTPUTS/reports/comparison/{comparison.md, *.csv}.
Usage: python scripts/compare_runs.py [--runs run_a run_b ...]   (default: every run found)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

from aes.config import DEFAULTS


def outputs_root() -> Path:
    root = Path(__file__).resolve().parents[1]
    return Path(os.environ.get("AES_OUTPUTS", (DEFAULTS.get("paths") or {}).get("outputs", root / "outputs")))


def read(p: Path) -> pd.DataFrame | None:
    for f in (p.with_suffix(".parquet"), p.with_suffix(".csv")):
        if f.exists():
            try:
                return pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
            except Exception:  # noqa: BLE001
                return None
    return None


def gates(report: Path) -> list[dict]:
    out = []
    if not report.exists():
        return out
    on = False
    for line in report.read_text().splitlines():
        if line.startswith("## Acceptance tests"):
            on = True
            continue
        if on and line.startswith("## "):
            break
        if on and line.startswith("| ") and not line.startswith(("| Kind", "| ---")):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 4:
                out.append({"kind": cells[0], "name": cells[1], "result": cells[2], "detail": cells[3][:300]})
    return out


def header_model(report: Path) -> str | None:
    if not report.exists():
        return None
    m = re.search(r"model: `([^`]+)`", report.read_text())
    return m.group(1) if m else None


def fmt(v, lo=None, hi=None, nd=3):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "missing"
    s = f"{v:.{nd}f}"
    if lo is not None and hi is not None and not pd.isna(lo):
        s += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--config", help="ignored (interface uniformity)")
    args = ap.parse_args()
    rp = outputs_root() / "reports"
    runs = args.runs or sorted({d.name for d in rp.glob("stage_*/*") if d.is_dir()})
    runs = [r for r in runs if r != "comparison"]
    out = rp / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Cross-run comparison", "",
         "Built from stage outputs only. `missing` means the stage did not run or did not write that number.",
         "Pilot runs use L2-ARCTIC + CMU ARCTIC (read speech; 4 native speakers, so native results are descriptive).",
         ""]

    # ---------------- status of every test and gate
    st = []
    for r in runs:
        for d in sorted(rp.glob(f"stage_*/{r}/report.md")):
            for g in gates(d):
                st.append({"run": r, "stage": d.parent.parent.name.replace("stage_", ""), **g})
    S = pd.DataFrame(st)
    if len(S):
        S.to_csv(out / "tests_and_gates.csv", index=False)
        bad = S[S.result.str.contains("FAIL|NO", regex=True)]
        L += ["## Failed tests and gates", "",
              bad[["run", "stage", "kind", "name", "result", "detail"]].to_markdown(index=False) if len(bad)
              else "None.", ""]
        gg = S[S.kind == "gate"]
        if len(gg):
            L += ["## Gates", "", gg[["run", "stage", "name", "result", "detail"]].to_markdown(index=False), ""]

    # ---------------- WER per group
    rows = []
    for r in runs:
        g = read(rp / "stage_1" / r / "group_wer")
        if g is None:
            continue
        g = g[g.split == "all"] if "split" in g else g
        for x in g.itertuples():
            rows.append({"run": r, "model": getattr(x, "model", None), "group": x.group, "speakers": x.speakers,
                         "ref_words": x.ref_words, "wer": x.wer})
    W = pd.DataFrame(rows)
    if len(W):
        W.to_csv(out / "wer_by_group.csv", index=False)
        L += ["## WER per group (all splits)", "", W.round(4).to_markdown(index=False), ""]

    # ---------------- RQ1
    rows = []
    for r in runs:
        pm = read(rp / "stage_3" / r / "probe_metrics")
        if pm is None:
            continue
        m = pm[(pm.analysis == "main") & (pm.test_group == "pooled")]
        row = {"run": r, "model": pm.model.iloc[0], "layer": pm.layer.iloc[0], "state": pm.state.iloc[0]}
        for fs in ("B-out", "probe", "probe+B-out", "B-all", "probe+B-all"):
            v = m[(m.feature_set == fs) & (m.metric == "auroc")]
            row[f"AUROC {fs}"] = fmt(*v[["value", "ci_lo", "ci_hi"]].iloc[0]) if len(v) else "missing"
        for fs in ("probe+B-out minus B-out", "probe+B-all minus B-all"):
            v = m[(m.feature_set == fs) & (m.metric == "auroc_diff")]
            row[f"gain: {fs}"] = fmt(*v[["value", "ci_lo", "ci_hi"]].iloc[0]) if len(v) else "missing"
        sc = pm[(pm.analysis == "sentence_control") & (pm.metric == "auroc_diff") & (pm.test_group == "pooled")]
        row["gain under sentence control"] = fmt(*sc[["value", "ci_lo", "ci_hi"]].iloc[0]) if len(sc) else "missing"
        rows.append(row)
    R1 = pd.DataFrame(rows)
    if len(R1):
        R1.to_csv(out / "rq1.csv", index=False)
        L += ["## RQ1: does the hidden state add to output confidence? (confirmation speakers)", "",
              R1.to_markdown(index=False), ""]
    rows = []
    for r in runs:
        pm = read(rp / "stage_3" / r / "probe_metrics")
        if pm is None:
            continue
        pg = pm[(pm.analysis == "main") & (pm.metric.isin(["auroc", "auroc_diff"]))
                & (pm.feature_set.isin(["B-out", "probe+B-out", "probe+B-out minus B-out"]))]
        for x in pg.itertuples():
            rows.append({"run": r, "feature_set": x.feature_set, "group": x.test_group,
                         "value": fmt(x.value, x.ci_lo, x.ci_hi), "n_errors": x.n_errors, "n_speakers": x.n_speakers})
    if rows:
        G = pd.DataFrame(rows)
        G.to_csv(out / "rq1_by_group.csv", index=False)
        L += ["### RQ1 per group", "", G.to_markdown(index=False), ""]

    # ---------------- RQ2
    rows = []
    for r in runs:
        tm = read(rp / "stage_4" / r / "transfer_metrics")
        sm = rp / "stage_4" / r / "summary.json"
        if tm is None or not sm.exists():
            continue
        s = json.loads(sm.read_text())
        v = tm[(tm.analysis == "main") & (tm.layer == s["layer"]) & (tm.feature_set == "probe")]
        for x in v[v.metric.isin(["T_ii", "T_ij", "noise_N", "rotation_R"])].itertuples():
            rows.append({"run": r, "layer": s["layer"], "train": x.train_group, "test": x.test_group,
                         "metric": x.metric, "value": fmt(x.value, x.ci_lo, x.ci_hi),
                         "low_powered": s.get("low_powered", {}).get(x.test_group)})
    if rows:
        R2 = pd.DataFrame(rows)
        R2.to_csv(out / "rq2.csv", index=False)
        L += ["## RQ2: transfer, noise N and rotation R at the chosen layer", "", R2.to_markdown(index=False), ""]

    # ---------------- RQ3
    rows = []
    for r in runs:
        rmap = read(rp / "stage_5" / r / "restoration_map")
        if rmap is None:
            continue
        for split in ("development", "confirmation"):
            d = rmap[(rmap.split == split) & (rmap.pair_type == "all") & (rmap.comp == "cross")
                     & (rmap.row_kind.isin(["single", "placebo_single"]))]
            if d.empty:
                continue
            sg = d[d.row_kind == "single"].sort_values("mean_restoration", ascending=False).head(1)
            if len(sg):
                x = sg.iloc[0]
                pl = d[(d.row_kind == "placebo_single") & (d.layer == x.layer)]
                rows.append({"run": r, "split": split, "peak cross-attn layer": int(x.layer),
                             "restoration": fmt(x.mean_restoration, x.ci_lo, x.ci_hi),
                             "placebo at that layer": fmt(*pl[["mean_restoration", "ci_lo", "ci_hi"]].iloc[0])
                             if len(pl) else "missing", "n_pairs": int(x.n_pairs)})
        pv = read(rp / "stage_5" / r / "pronunciation_validation")
        if pv is not None:
            for x in pv[pv.term == "deviant"].itertuples():
                rows.append({"run": r, "split": f"pronunciation ({x.ablation})",
                             "restoration": f"deviant coef {x.coef:.3f} [{x.ci_lo:.3f}, {x.ci_hi:.3f}] p={x.p:.3g}",
                             "n_pairs": x.n_rows})
    if rows:
        R3 = pd.DataFrame(rows)
        R3.to_csv(out / "rq3.csv", index=False)
        L += ["## RQ3: patching peak vs placebo; pronunciation-label validation", "", R3.to_markdown(index=False), ""]

    # ---------------- RQ4
    rows = []
    for r in runs:
        sm = read(rp / "stage_6" / r / "summaries")
        cm = read(rp / "stage_6" / r / "contrasts")
        if sm is not None:
            for x in sm.itertuples():
                rows.append({"run": r, "eval": x.eval, "estimator": x.estimator,
                             "worst_group_auroc": round(x.worst_group_auroc, 4), "worst_group": x.worst_group,
                             "intercept_range": round(x.intercept_range, 4), "catch_range": round(x.catch_range, 4)})
        if cm is not None:
            for x in cm.itertuples():
                rows.append({"run": r, "eval": x.eval, "estimator": x.contrast,
                             "worst_group_auroc": fmt(x.value, x.ci_lo, x.ci_hi)})
    if rows:
        R4 = pd.DataFrame(rows)
        R4.to_csv(out / "rq4.csv", index=False)
        L += ["## RQ4: worst-group AUROC and calibration spread", "", R4.to_markdown(index=False), ""]

    # ---------------- Stage 7 headline numbers
    rows = []
    for r in runs:
        s = {}
        for st in ("stage_7", "stage_7b"):
            f = rp / st / r / "summary.json"
            if f.exists():
                s.update(json.loads(f.read_text()))
        if s:
            flat = {"run": r}
            for k, v in s.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        flat[f"{k}[{kk}]"] = round(vv, 4) if isinstance(vv, float) else vv
                else:
                    flat[k] = round(v, 4) if isinstance(v, float) else v
            rows.append(flat)
    if rows:
        R7 = pd.DataFrame(rows).T.reset_index()
        R7.to_csv(out / "explore_headlines.csv", index=False)
        L += ["## Exploratory headline numbers (Stages 7 and 7b, development CV)", "", R7.to_markdown(index=False), ""]

    (out / "comparison.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
