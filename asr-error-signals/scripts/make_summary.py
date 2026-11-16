#!/usr/bin/env python
"""Write outputs/reports/results_summary.md: acceptance status of every stage report for this
run, plus one table per research question from the stage outputs (numbers as measured;
missing results are stated, never estimated)."""
from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

from aes.config import load_config
from aes.runlog import run_metadata


def acceptance_rows(report_md: str) -> list[str]:
    out, on = [], False
    for line in report_md.splitlines():
        if line.startswith("## Acceptance tests"):
            on = True
            continue
        if on and line.startswith("## "):
            break
        if on and line.startswith("| ") and not line.startswith("| Kind") and not line.startswith("| ---"):
            out.append(line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rp = cfg.paths.reports
    run = cfg["run_name"]
    L = [f"# Results summary: {run}", "", f"Model `{cfg.model}`, corpora `{cfg.corpus_set}`, groups `{cfg.group_scheme}`.",
         "", f"Git: `{run_metadata(cfg)['git'].get('commit')}`", "",
         "Read and speech-command corpora only (Sonos, L2-ARCTIC are read speech); see the stage reports for limits.", "",
         "## Acceptance tests and gates by stage", "", "| Stage | Kind | Name | Result | Detail |", "| --- | --- | --- | --- | --- |"]
    for d in sorted(rp.glob(f"stage_*/{run}/report.md")):
        st = d.parent.parent.name.replace("stage_", "")
        for r in acceptance_rows(d.read_text()):
            L.append(f"| {st} " + r)
    # RQ1
    L += ["", "## RQ1: does the hidden state add to output confidence?", ""]
    p = cfg.paths.probes / cfg.model_tag / cfg.corpus_set / "probe_metrics.parquet"
    if p.exists():
        pm = pd.read_parquet(p)
        v = pm[(pm.metric == "auroc_diff") & (pm.analysis == "main")]
        L.append(v[["feature_set", "test_group", "value", "ci_lo", "ci_hi", "n_words", "n_errors", "n_speakers"]]
                 .round(4).to_markdown(index=False))
    else:
        L.append("Not run.")
    # RQ2
    L += ["", "## RQ2: transfer, noise N and rotation R (chosen layer)", ""]
    p = cfg.paths.probes / cfg.model_tag / cfg.corpus_set / "transfer_metrics.parquet"
    if p.exists():
        tm = pd.read_parquet(p)
        v = tm[(tm.analysis == "main") & tm.metric.isin(["noise_N", "rotation_R"]) & tm.get("primary", True)]
        if len(v):
            L.append(v.groupby(["feature_set", "metric"]).value.agg(["mean", "count"]).round(4).reset_index()
                     .to_markdown(index=False))
            L.append("")
            L.append(v[["feature_set", "train_group", "test_group", "metric", "value", "ci_lo", "ci_hi"]].round(4)
                     .to_markdown(index=False))
    else:
        L.append("Not run.")
    # RQ3
    L += ["", "## RQ3: patching and error regimes", ""]
    s5 = rp / "stage_5" / run
    for name in ("restoration_map", "pronunciation_validation", "regimes_by_group"):
        f = s5 / f"{name}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if name == "restoration_map":
                df = df[(df.row_kind.isin(["single", "placebo_single"])) & (df.comp == "cross") & (df.pair_type == "all")]
            L += [f"### {name}", "", df.round(4).head(80).to_markdown(index=False), ""]
    if not s5.exists():
        L.append("Not run.")
    # RQ4
    L += ["", "## RQ4: fairer confidence", ""]
    f = rp / "stage_6" / run / "contrasts.parquet"
    if f.exists():
        L.append(pd.read_parquet(f).round(4).to_markdown(index=False))
        sm = rp / "stage_6" / run / "summaries.parquet"
        if sm.exists():
            L += ["", pd.read_parquet(sm).round(4).to_markdown(index=False)]
    else:
        L.append("Not run.")
    out = rp / f"results_summary_{run}.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
