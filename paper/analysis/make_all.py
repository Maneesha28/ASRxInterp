"""Build every figure, table and number of the paper from the result bundles.

    python paper/analysis/make_all.py

Reads asr-error-signals/results/aes_results_*.tar.gz (newest copy of each report wins) and writes
    paper/figures/*.pdf (+ .png previews)
    paper/tables/*.tex      (\\input by the sections)
    paper/analysis/numbers.md   every number the text quotes, with its interval and source bundle
Results that have not arrived yet (extra natives, Speech Accent Archive, Stage 13, VibeVoice) are listed
as pending in numbers.md and their figure or table is skipped.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundles import source_of, table  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
FIG, TAB = PAPER / "figures", PAPER / "tables"
NUMBERS = Path(__file__).resolve().parent / "numbers.md"

# (short name, report tag, label)
MODELS = [("small", "whisper_small", "Whisper small"),
          ("medium", "whisper_medium", "Whisper medium"),
          ("large_v3", "whisper_large_v3", "Whisper large-v3"),
          ("wav2vec2", "wav2vec2_large", "wav2vec2-large")]
WHISPER = MODELS[:3]

# Validated categorical slots 1-3 (dataviz reference palette, light mode); text stays in text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLASS_COLOR = {"N": BLUE, "C": ORANGE, "D": AQUA}
MODEL_COLOR = {"small": BLUE, "medium": ORANGE, "large_v3": AQUA}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "pdf.fonttype": 42, "savefig.dpi": 300,
})
COL1, COL2 = 3.15, 6.5          # ACL single and double column widths, inches

lines: list[str] = []           # numbers.md
pending: list[str] = []


def pts(x: float) -> str:
    """Rate difference in percentage points, e.g. +2.3."""
    return f"{100 * x:+.1f}"


def ci(lo: float, hi: float) -> str:
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def row(df: pd.DataFrame, **kw) -> pd.Series:
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= df[k].astype(str).values == str(v)
    return df[m].iloc[0]


def q(df: pd.DataFrame, name: str) -> pd.Series:
    return df.set_index("quantity").loc[name]


def save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def write_tex(name: str, body: str) -> None:
    TAB.mkdir(exist_ok=True)
    (TAB / f"{name}.tex").write_text(body)


# ---------------------------------------------------------------- Stage 8 + 9: the penalty

def penalty() -> pd.DataFrame:
    wer = table("comparison/wer_by_group.csv")
    rows = []
    for short, tag, label in MODELS:
        d = table(f"stage_8/pilot_{tag}/decisive_tests.csv")
        c = table(f"stage_9/l2chan_{tag}/original_vs_matched.csv")
        p1 = row(d, id="P1", contrast="C - N")
        chk = row(d, id="P1", contrast="D - C (check)")
        mt = row(c, id="P1")
        lo_m, hi_m = ast.literal_eval(mt.ci_matched)
        w = wer[wer.run == f"pilot_{tag}"].set_index("group").wer
        rows.append(dict(short=short, label=label, wer_N=w["native"], wer_L=w["nonnative"],
                         N=p1.mean_N, C=p1.mean_C, D=p1.mean_D, P1=p1.estimate, lo=p1.ci_lo, hi=p1.ci_hi,
                         DC=chk.estimate, DC_lo=chk.ci_lo, DC_hi=chk.ci_hi,
                         P1m=mt.penalty_matched, lo_m=lo_m, hi_m=hi_m, share=mt.share_remaining,
                         n_N=p1.n_N, n_C=p1.n_C))
    P = pd.DataFrame(rows)
    lines.append("## Stage 8 and 9: the accent penalty on correctly pronounced words\n")
    lines.append(f"Sources: {source_of('stage_8/pilot_whisper_large_v3/decisive_tests.csv')}, "
                 f"{source_of('stage_9/l2chan_whisper_large_v3/original_vs_matched.csv')}\n")
    for r in P.itertuples():
        lines.append(f"- {r.label}: WER native {100*r.wer_N:.1f}%, non-native {100*r.wer_L:.1f}%. "
                     f"Word error N {100*r.N:.1f}%, C {100*r.C:.1f}%, D {100*r.D:.1f}%. "
                     f"P1 = C-N {pts(r.P1)} {ci(r.lo, r.hi)} points; ratio C/N {r.C / r.N:.1f}. "
                     f"Check D-C {pts(r.DC)} {ci(r.DC_lo, r.DC_hi)}. "
                     f"Channel-matched P1 {pts(r.P1m)} {ci(r.lo_m, r.hi_m)}, {100*r.share:.0f}% remains.")
    lines.append(f"- Words: N {int(P.n_N[0])}, C {int(P.n_C[0])}.\n")

    # Figure 1: error rates by class (a) and P1 before / after channel matching (b)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    x = np.arange(len(P))
    w = 0.26
    names = {"N": "native", "C": "non-native, correctly pronounced", "D": "non-native, mispronounced"}
    for k, cls in enumerate(["N", "C", "D"]):
        a.bar(x + (k - 1) * w, 100 * P[cls], w - 0.03, color=CLASS_COLOR[cls], label=names[cls])
    a.set_xticks(x, [l.replace(" ", "\n", 1) for l in P.label])
    a.set_ylabel("word error rate (%)")
    a.set_title("(a) Error rate of the same words at the same positions", loc="left")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=6.3,
             handlelength=1.2, columnspacing=1.0)

    yy = np.arange(len(P))[::-1]
    for off, (col, lo, hi, lab, mk) in zip([0.13, -0.13], [("P1", "lo", "hi", "original recordings", "o"),
                                                          ("P1m", "lo_m", "hi_m", "native audio channel-matched", "s")]):
        b.errorbar(100 * P[col], yy + off, xerr=[100 * (P[col] - P[lo]), 100 * (P[hi] - P[col])], fmt=mk,
                   color=ORANGE if mk == "o" else INK2, ms=4, lw=1.2, capsize=0, label=lab)
    b.axvline(0, color=INK2, lw=0.8)
    b.set_yticks(yy, P.label)
    b.set_xlabel("penalty C - N (percentage points)")
    b.grid(axis="x", color=GRID)
    b.grid(axis="y", visible=False)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.2), fontsize=6.3, ncol=1)
    b.set_title("(b) Penalty with 95% interval", loc="left")
    save(fig, "fig_penalty")

    body = ["\\begin{tabular}{lrrrrrl}", "\\toprule",
            "& \\multicolumn{2}{c}{WER (\\%)} & \\multicolumn{2}{c}{word error (\\%)} & \\multicolumn{2}{c}{penalty C$-$N (points)} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
            "Model & native & non-nat. & N & C & original & channel-matched \\\\", "\\midrule"]
    for r in P.itertuples():
        body.append(f"{r.label} & {100*r.wer_N:.1f} & {100*r.wer_L:.1f} & {100*r.N:.1f} & {100*r.C:.1f} & "
                    f"{pts(r.P1)} {ci(r.lo, r.hi)} & {pts(r.P1m)} {ci(r.lo_m, r.hi_m)} \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tab_penalty", "\n".join(body) + "\n")
    return P


# ---------------------------------------------------------------- Stage 10: logit lens

def logit_lens() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.0), sharex=True)
    lines.append("## Stage 10: logit lens on the matched words (C - N gap by decoder depth)\n")
    for short, tag, label in WHISPER:
        g = table(f"stage_10/pilot_{tag}/gap_by_layer.csv")
        if g is None:
            pending.append(f"Stage 10 {label}")
            continue
        for ax, meas, scale in [(axes[0], "lp_ref", 1.0), (axes[1], "top1_ref", 100.0)]:
            s = g[(g.measure == meas) & (g.contrast == "C - N")].sort_values("depth")
            s = s[s.depth > 0]
            ax.plot(s.depth, scale * s.gap, color=MODEL_COLOR[short], label=label)
            ax.fill_between(s.depth, scale * s.ci_lo, scale * s.ci_hi, color=MODEL_COLOR[short], alpha=0.15, lw=0)
        t = g[(g.measure == "top1_ref") & (g.contrast == "C - N")].sort_values("depth")
        nat = g[(g.measure == "top1_ref") & (g.contrast == "C - N")].set_index("layer").mean_N
        first = nat[nat >= 0.5 * nat.iloc[-1]].index.min()
        fin = t.iloc[-1]
        at = t[t.layer == first].iloc[0]
        lines.append(f"- {label}: native words readable from layer {first} (depth {at.depth:.2f}). "
                     f"Top-1 gap there {pts(at.gap)} {ci(at.ci_lo, at.ci_hi)}; final {pts(fin.gap)} "
                     f"{ci(fin.ci_lo, fin.ci_hi)} points.")
    axes[0].set_ylabel("log-prob. of correct word, C - N")
    axes[1].set_ylabel("top-1 rate, C - N (points)")
    for ax, t in zip(axes, ["(a) Log-probability gap", "(b) Top-1 gap"]):
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("decoder depth (0 = first layer, 1 = output)")
        ax.set_title(t, loc="left")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_logit_lens")
    lines.append("")


# ---------------------------------------------------------------- Stage 11: cross-attention scaling

def cross_attention() -> None:
    lines.append("## Stage 11: scaling the decoder's cross-attention output\n")
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    for k, (short, tag, label) in enumerate(WHISPER):
        c = table(f"stage_11/l2chan_{tag}/conditions.csv")
        if c is None:
            pending.append(f"Stage 11 {label}")
            continue
        s = c[c.scope == "all"].sort_values("alpha")
        a = np.r_[1.0, s.alpha.values]
        d = np.r_[0.0, s.dP1.values]
        lo = np.r_[0.0, s.dP1_lo.values]
        hi = np.r_[0.0, s.dP1_hi.values]
        o = np.argsort(a)
        xs = a[o] + (k - 1) * 0.015
        ax.errorbar(xs, 100 * d[o], yerr=[100 * (d[o] - lo[o]), 100 * (hi[o] - d[o])], color=MODEL_COLOR[short],
                    marker="o", ms=4, lw=1.5, capsize=0, label=label)
        for r in s.itertuples():
            lines.append(f"- {label}, all layers x{r.alpha}: change in P1 {pts(r.dP1)} {ci(r.dP1_lo, r.dP1_hi)}; "
                         f"native error change {pts(r.d_err_N)} points.")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("cross-attention scale (all decoder layers)")
    ax.set_ylabel("change in penalty (points)")
    ax.set_xticks([0.8, 1.0, 1.2, 1.5])
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_cross_attention")
    lines.append("")


# ---------------------------------------------------------------- Stage 12: cross-splicing

def splice(prefix: str = "splice", models=MODELS, name: str = "") -> pd.DataFrame | None:
    rows, cells = [], []
    for short, tag, label in models:
        base = f"stage_12/{prefix}_{tag}" if tag else f"stage_12/{prefix}"
        e = table(f"{base}/effects.csv")
        if e is None:
            pending.append(f"Stage 12 {label}")
            continue
        pc = table(f"{base}/effects_prefix_clean.csv")
        la = table(f"{base}/effects_loudness_adjusted.csv")
        l1 = table(f"{base}/same_l1.csv")
        r = dict(short=short, label=label)
        for k in ["LL", "LN", "NL", "NN", "L_self", "N_self", "CE", "WE", "CE_N", "CE_L", "WE_N", "WE_L",
                  "total", "context_share", "penalty_unspliced", "splice_cost_N", "splice_cost_L"]:
            v = q(e, k)
            r[k], r[k + "_lo"], r[k + "_hi"] = v.estimate, v.ci_lo, v.ci_hi
        if pc is not None:
            for k in ["CE", "WE", "context_share"]:
                v = q(pc, k)
                r["pc_" + k], r["pc_" + k + "_lo"], r["pc_" + k + "_hi"] = v.estimate, v.ci_lo, v.ci_hi
        if la is not None:
            for k in ["CE_adj", "WE_adj"]:
                v = q(la, k)
                r[k], r[k + "_lo"], r[k + "_hi"] = v.estimate, v.ci_lo, v.ci_hi
        if l1 is not None:
            for k in ["gap_same", "gap_diff", "gap_same_minus_diff"]:
                v = q(l1, k)
                r[k], r[k + "_lo"], r[k + "_hi"] = v.estimate, v.ci_lo, v.ci_hi
        rows.append(r)
    if not rows:
        return None
    S = pd.DataFrame(rows)
    lines.append(f"## Stage 12{name}: cross-splicing (word effect WE, context effect CE)\n")
    for r in S.itertuples():
        s = (f"- {r.label}: cells LL {100*r.LL:.1f}, LN {100*r.LN:.1f}, NL {100*r.NL:.1f}, NN {100*r.NN:.1f}, "
             f"L self {100*r.L_self:.1f}, N self {100*r.N_self:.1f} (%). "
             f"WE {pts(r.WE)} {ci(r.WE_lo, r.WE_hi)}; CE {pts(r.CE)} {ci(r.CE_lo, r.CE_hi)}; "
             f"context share {100*r.context_share:.0f}%. Splice cost N {pts(r.splice_cost_N)}, "
             f"L {pts(r.splice_cost_L)}.")
        if hasattr(r, "pc_CE"):
            s += f" Prefix-clean CE {pts(r.pc_CE)} {ci(r.pc_CE_lo, r.pc_CE_hi)}, WE {pts(r.pc_WE)} {ci(r.pc_WE_lo, r.pc_WE_hi)}."
        if hasattr(r, "CE_adj"):
            s += f" Loudness-adjusted CE {pts(r.CE_adj)} {ci(r.CE_adj_lo, r.CE_adj_hi)}, WE {pts(r.WE_adj)}."
        if hasattr(r, "gap_same"):
            s += (f" Same-L1 host gap {pts(r.gap_same)} {ci(r.gap_same_lo, r.gap_same_hi)} vs other hosts "
                  f"{pts(r.gap_diff)} {ci(r.gap_diff_lo, r.gap_diff_hi)}; difference {pts(r.gap_same_minus_diff)} "
                  f"{ci(r.gap_same_minus_diff_lo, r.gap_same_minus_diff_hi)}.")
        lines.append(s)
    lines.append("")
    return S


def splice_figures(S: pd.DataFrame) -> None:
    # Figure 3a: the 2x2 cells; 3b: WE and CE, all words and prefix-clean
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    x = np.arange(len(S))
    w = 0.2
    spec = [("NN", "native word, native host", BLUE, None), ("NL", "native word, accented host", BLUE, "////"),
            ("LN", "accented word, native host", ORANGE, None), ("LL", "accented word, accented host", ORANGE, "////")]
    for k, (cell, lab, col, hatch) in enumerate(spec):
        a.bar(x + (k - 1.5) * w, 100 * S[cell], w - 0.03, color=col if hatch is None else "white",
              edgecolor=col, hatch=hatch, lw=1.0, label=lab)
    a.set_xticks(x, [l.replace(" ", "\n", 1) for l in S.label])
    a.set_ylabel("error of the pasted word (%)")
    a.set_title("(a) The same word audio in different recordings", loc="left")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.3, ncol=2)

    yy = np.arange(len(S))[::-1]
    for off, (col, lab, colr, mk) in zip([0.2, 0.0, -0.2], [("WE", "word effect", ORANGE, "o"),
                                                           ("CE", "context effect", BLUE, "s"),
                                                           ("pc_CE", "context effect, clean prefix", INK2, "^")]):
        if col not in S:
            continue
        b.errorbar(100 * S[col], yy + off, xerr=[100 * (S[col] - S[col + "_lo"]), 100 * (S[col + "_hi"] - S[col])],
                   fmt=mk, color=colr, ms=4, lw=1.2, capsize=0, label=lab)
    b.axvline(0, color=INK2, lw=0.8)
    b.set_yticks(yy, S.label)
    b.set_xlabel("effect (percentage points)")
    b.grid(axis="x", color=GRID)
    b.grid(axis="y", visible=False)
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.2), fontsize=6.3, ncol=1)
    b.set_title("(b) Word and context effects, 95% interval", loc="left")
    save(fig, "fig_splice")

    if "gap_same" in S:
        fig, ax = plt.subplots(figsize=(COL1, 2.3), layout="constrained")
        for off, (col, lab, colr, mk) in zip([0.12, -0.12], [("gap_diff", "host of another first language", ORANGE, "o"),
                                                            ("gap_same", "host of the same first language", BLUE, "s")]):
            ax.errorbar(100 * S[col], yy + off, xerr=[100 * (S[col] - S[col + "_lo"]), 100 * (S[col + "_hi"] - S[col])],
                        fmt=mk, color=colr, ms=4, lw=1.2, capsize=0, label=lab)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(yy, S.label)
        ax.set_xlabel("accented minus native word, same host (points)")
        ax.grid(axis="x", color=GRID)
        ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=1)
        save(fig, "fig_same_l1")

    body = ["\\begin{tabular}{lllll}", "\\toprule",
            "Model & word effect & context effect & CE, clean prefix & CE, equal cut loudness \\\\", "\\midrule"]
    for r in S.itertuples():
        pc = f"{pts(r.pc_CE)} {ci(r.pc_CE_lo, r.pc_CE_hi)}" if hasattr(r, "pc_CE") else "--"
        la = f"{pts(r.CE_adj)} {ci(r.CE_adj_lo, r.CE_adj_hi)}" if hasattr(r, "CE_adj") else "--"
        body.append(f"{r.label} & {pts(r.WE)} {ci(r.WE_lo, r.WE_hi)} & {pts(r.CE)} {ci(r.CE_lo, r.CE_hi)} & {pc} & {la} \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tab_splice", "\n".join(body) + "\n")


# ---------------------------------------------------------------- results still to come

def stage8_runs(prefix: str, title: str, models=MODELS) -> pd.DataFrame | None:
    rows = []
    for short, tag, label in models:
        run = f"{prefix}_{tag}" if tag else prefix
        d = table(f"stage_8/{run}/decisive_tests.csv")
        if d is None:
            pending.append(f"{title}: {label}")
            continue
        p1 = row(d, id="P1", contrast="C - N")
        rows.append(dict(label=label, N=p1.mean_N, C=p1.mean_C, D=p1.mean_D, P1=p1.estimate, lo=p1.ci_lo,
                         hi=p1.ci_hi, n_N=p1.n_N, n_C=p1.n_C, src=source_of(f"stage_8/{run}/decisive_tests.csv")))
    if not rows:
        return None
    R = pd.DataFrame(rows)
    lines.append(f"## {title}\n")
    for r in R.itertuples():
        lines.append(f"- {r.label}: N {100*r.N:.1f}%, C {100*r.C:.1f}%, D {100*r.D:.1f}%; P1 {pts(r.P1)} "
                     f"{ci(r.lo, r.hi)}; words N {int(r.n_N)}, C {int(r.n_C)} ({r.src})")
    lines.append("")
    return R


def replication_table(parts: list[tuple[str, pd.DataFrame | None]]) -> None:
    parts = [(t, R) for t, R in parts if R is not None]
    if not parts:
        return
    body = ["\\begin{tabular}{llrrl}", "\\toprule", "Data & Model & N (\\%) & C (\\%) & penalty C$-$N (points) \\\\",
            "\\midrule"]
    for t, R in parts:
        for i, r in enumerate(R.itertuples()):
            body.append(f"{t if i == 0 else ''} & {r.label} & {100*r.N:.1f} & {100*r.C:.1f} & {pts(r.P1)} {ci(r.lo, r.hi)} \\\\")
        body.append("\\midrule")
    body[-1] = "\\bottomrule"
    body.append("\\end{tabular}")
    write_tex("tab_replication", "\n".join(body) + "\n")


def stage13() -> None:
    rows = []
    for short, tag, label in WHISPER:
        c = table(f"stage_13/pilot_{tag}/conditions.csv")
        if c is None:
            pending.append(f"Stage 13 {label}")
            continue
        c["label"], c["short"] = label, short
        rows.append(c)
    if not rows:
        return
    C = pd.concat(rows)
    lines.append("## Stage 13: setting encoder directions to the native mean\n")
    for r in C.itertuples():
        if r.condition == "base":
            lines.append(f"- {r.label} base P1 {pts(r.P1)} {ci(r.P1_lo, r.P1_hi)}")
        else:
            lines.append(f"- {r.label} {r.condition}: dP1 {pts(r.dP1)} {ci(r.dP1_lo, r.dP1_hi)}; "
                         f"native error change {pts(r.d_err_N)} {ci(r.d_err_N_lo, r.d_err_N_hi)}")
    lines.append("")
    E = C[C.condition != "base"].copy()
    dirs = ["accent_k1", "accent_k8", "probe_k1", "random_k8"]
    dir_color = {"accent_k1": ORANGE, "accent_k8": ORANGE, "probe_k1": BLUE, "random_k8": INK2}
    dir_mark = {"accent_k1": "o", "accent_k8": "s", "probe_k1": "^", "random_k8": "x"}
    fig, axes = plt.subplots(1, len(rows), figsize=(COL2, 2.0), sharey=True, squeeze=False)
    for ax, (short, g) in zip(axes[0], E.groupby("short", sort=False)):
        layers = sorted(g.layer.dropna().unique())
        for k, d in enumerate(dirs):
            s = g[g.direction == d].sort_values("layer")
            if s.empty:
                continue
            xs = np.array([layers.index(v) for v in s.layer]) + (k - 1.5) * 0.12
            ax.errorbar(xs, 100 * s.dP1, yerr=[100 * (s.dP1 - s.dP1_lo), 100 * (s.dP1_hi - s.dP1)], fmt=dir_mark[d],
                        color=dir_color[d], ms=4, lw=1.2, capsize=0, label=d.replace("_", " "))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(layers)), [f"block {int(v)}" for v in layers])
        ax.set_title(g.label.iloc[0], loc="left")
    axes[0][0].set_ylabel("change in penalty (points)")
    axes[0][0].legend(frameon=False, fontsize=6.3)
    fig.tight_layout()
    save(fig, "fig_stage13")


def main() -> int:
    P = penalty()
    logit_lens()
    cross_attention()
    S = splice()
    if S is not None:
        splice_figures(S)
    nat = stage8_runs("natives", "Stage 8 with all native CMU ARCTIC speakers")
    saa = stage8_runs("saa", "Stage 8 on the Speech Accent Archive")
    vv_a = stage8_runs("vibevoice_arctic", "Stage 8, VibeVoice-ASR on ARCTIC", [("vv", "", "VibeVoice-ASR")])
    vv_s = stage8_runs("vibevoice_saa", "Stage 8, VibeVoice-ASR on the Speech Accent Archive",
                       [("vv", "", "VibeVoice-ASR")])
    vv_sp = splice("vibevoice_splice", [("vv", "", "VibeVoice-ASR")], name=", VibeVoice-ASR")
    replication_table([("ARCTIC, all natives", nat), ("ARCTIC", vv_a), ("Speech Accent Archive", saa),
                       ("Speech Accent Archive", vv_s)])
    stage13()
    del P, vv_sp
    head = ["# Numbers quoted in the paper", "",
            "Generated by paper/analysis/make_all.py. Rates are percentages; differences are percentage points "
            "with 95% bootstrap intervals in brackets. Do not edit by hand.", ""]
    if pending:
        head += ["## Pending (no bundle has these yet)", ""] + [f"- {p}" for p in pending] + [""]
    NUMBERS.write_text("\n".join(head + lines) + "\n")
    print(f"wrote {FIG}, {TAB}, {NUMBERS}; pending: {len(pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
