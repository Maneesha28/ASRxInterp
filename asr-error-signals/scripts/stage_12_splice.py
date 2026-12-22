#!/usr/bin/env python
"""Stage 12 (exploratory): cross-splicing. Is the accent penalty in the word, or in its context?

Stage 8 found that words a non-native speaker pronounced correctly are recognized worse than
native readings of the same words, and that nearby mispronunciations make it worse. That could
mean two different things:
  (word)     something in the word's own audio (rhythm, vowel quality) that the annotators did not
             mark makes it harder to recognize, wherever it appears;
  (context)  the model reacts to the accent of the surrounding speech and recognizes every word
             worse, even one that sounds native.
Cross-splicing separates the two. A word's audio is cut out of one recording and pasted into
another speaker's recording of the same sentence, replacing that speaker's own word. The same
word audio can then be heard in a native and in an accented context.

Design. A "slot" is a word position (sentence, word index). For each slot:
  L donor  one non-native speaker's correctly pronounced word (annotated, no marked error)
  N donor  one native speaker's word (recording-matched copy from Stage 9, so the channel matches)
  N hosts  two other native speakers' recordings of the sentence (matched copies)
  L hosts  two other non-native speakers' recordings of the sentence
Each donor word goes into each host (word replaced), and also back into its own recording ("self",
which reproduces the original audio exactly). That is 2 donors x 5 recordings = 10 per slot.
Every host splice changes the voice for one word, in both host types, so the voice-change cost is
the same on both sides of each comparison.

Cells (error rate of the pasted word): LL, LN, NL, NN = (word source, host type).
  context effect  CE_L = LL - LN   the same non-native word, accented minus native context
                  CE_N = NL - NN   the same native word, accented minus native context
  word effect     WE_N = LN - NN   non-native minus native word, both in native context
                  WE_L = LL - NL   non-native minus native word, both in accented context
  total           LL - NN, split into context and word parts (each the average of its two
                  estimates, which add up exactly to the total)
Primary outcome, fixed before seeing data: the context effect CE = (CE_L + CE_N) / 2 and its share
of the total. CE > 0 means the model reacts to the speaker's accent beyond the word itself.
Secondary: the splice cost (NN - N self, LL - L self), errors on the other words of the sentence.

Robustness checks (added after the first run, which found a larger splice cost for non-native recordings):
  cut quality  loudness at every cut point, scaled from the recording's background (0) to its speech
               level (1). Compared between native and non-native recordings, and the effects are
               recomputed on slots whose every cut falls in a pause (<= quiet_cut, also 0.2 and 0.4).
  loudness     a linear model over all slots: error ~ cell + cut loudness (host, donor), giving the
               effects at equal cut loudness.
  same L1      within accented hosts, the non-native minus native word error when the host shares the
               donor's first language vs when it does not (the same host gets both words, so host
               difficulty cancels). Tests whether accented words benefit from a matching accent.
  carry-over   the effects recomputed on recordings in which every word before the target was
               recognized correctly, so an earlier error cannot pull the target wrong. This selects
               easier recordings, more so in accented hosts, so it is a conservative test of CE.

Steps:
  align    word times for every L2-ARCTIC and CMU ARCTIC recording with a CTC forced aligner;
           checked against the annotators' word times in L2-ARCTIC (GPU recommended, ~10 min)
  build    choose slots, write the spliced recordings and the `splice` manifest (CPU)
  (decode  scripts/stage_1_decode.py with configs/splice/splice_<model>.yaml)
  analyze  the cells and effects above, per model (CPU)

Usage:
  python scripts/stage_12_splice.py --config configs/splice/splice_whisper_large_v3.yaml --step align
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_8_accent_penalty as s8  # noqa: E402

from aes.align.normalize import split_reference  # noqa: E402
from aes.config import Config, load_config  # noqa: E402
from aes.data.audio import SR, load_audio  # noqa: E402
from aes.data.builders import l2arctic_annotation_path  # noqa: E402
from aes.data.manifest import finalize, load_manifest  # noqa: E402
from aes.io import hash_unit, write_json, write_table  # noqa: E402
from aes.runlog import Report, seed_everything  # noqa: E402

FADE_S = 0.01
DEFAULTS = {"aligner": "facebook/wav2vec2-large-960h", "n_slots": 1600, "min_word_s": 0.10, "min_chars": 3,
            "native_corpus": "cmu_arctic_l2chan", "native_align_corpus": "cmu_arctic",
            "max_boundary_err_s": 0.05, "quiet_cut": 0.3,
            "min_l1_pairs": 30}


def sdir(cfg: Config) -> Path:
    return cfg.paths.outputs / "splice"


def opts(cfg: Config) -> dict:
    return {**DEFAULTS, **(cfg.get("splice") or {})}


# ------------------------------------------------------------------ step: align
def step_align(cfg, rep, args):
    from aes.align.forced import CTCAligner, textgrid_word_times
    o = opts(cfg)
    out = sdir(cfg) / "alignments.parquet"
    if out.exists() and not args.rebuild:
        rep.add("Alignments", f"exist: `{out}` (use --rebuild to redo)")
        A = pd.read_parquet(out)
    else:
        al = CTCAligner(o["aligner"])
        rows, n_fail = [], 0
        for corpus in ("l2arctic", o["native_align_corpus"]):
            man = load_manifest(cfg.paths, corpus)
            for j, r in enumerate(man.itertuples()):
                words = split_reference(r.ref_text, corpus)[0]
                x = load_audio(r.audio_path, r.start_s, r.end_s)
                t = al.align(x, words)
                if t is None:
                    n_fail += 1
                    continue
                st, en, cs, ce = t
                for i, w in enumerate(words):
                    rows.append((r.utt_id, corpus, i, w, st[i], en[i], cs[i], ce[i], len(x) / SR))
                if j % 1000 == 0:
                    print(f"[12] align {corpus} {j}/{len(man)}", flush=True)
        A = pd.DataFrame(rows, columns=["utt_id", "corpus", "ref_idx", "word", "start", "end", "cut_start",
                                        "cut_end", "utt_dur"])
        out.parent.mkdir(parents=True, exist_ok=True)
        A.to_parquet(out, index=False)
        rep.check("forced alignment succeeded for nearly all recordings", n_fail <= 0.01 * A.utt_id.nunique(),
                  f"{A.utt_id.nunique()} aligned, {n_fail} failed")
    # check against the annotators' word times (L2-ARCTIC annotated subset)
    man = load_manifest(cfg.paths, "l2arctic")
    ann = man[man.has_phone_annotation.fillna(False).astype(bool)]
    Ai = A[A.corpus == "l2arctic"].set_index(["utt_id", "ref_idx"])
    errs = []
    for r in ann.itertuples():
        try:
            tg = textgrid_word_times(l2arctic_annotation_path(r.audio_path), split_reference(r.ref_text, "l2arctic")[0])
        except Exception:  # noqa: BLE001
            continue
        for i, (s, e) in tg.items():
            if (r.utt_id, i) in Ai.index:
                a = Ai.loc[(r.utt_id, i)]
                errs.append((a.start - s, a.end - e))
    D = np.array(errs)                     # signed: aligner minus annotator (positive = aligner later)
    E = np.abs(D)
    if len(E):
        med, p90 = float(np.median(E)), float(np.quantile(E, 0.9))
        bias_s, bias_e = float(np.median(D[:, 0])), float(np.median(D[:, 1]))
        rep.check(f"word boundaries agree with the annotators (median error <= {o['max_boundary_err_s']} s)",
                  med <= o["max_boundary_err_s"],
                  f"median {med * 1000:.0f} ms, 90th percentile {p90 * 1000:.0f} ms over {len(E)} words")
        rep.add("Boundary error by side",
                f"Starts: median absolute error {np.median(E[:, 0]) * 1000:.0f} ms, median signed error "
                f"{bias_s * 1000:+.0f} ms. Ends: median absolute error {np.median(E[:, 1]) * 1000:.0f} ms, median "
                f"signed error {bias_e * 1000:+.0f} ms. A positive signed error means the aligner puts the "
                "boundary later than the annotators. A large signed error is a constant shift, which matters "
                "less than scatter, because the cuts sit midway between words.")
        write_json({"median_s": med, "p90_s": p90, "n_words": len(E),
                    "median_start_s": float(np.median(E[:, 0])), "median_end_s": float(np.median(E[:, 1])),
                    "signed_median_start_s": bias_s, "signed_median_end_s": bias_e},
                   sdir(cfg) / "alignment_check.json")
    else:
        rep.check("annotated word times available for the alignment check", False, "none read")


# ------------------------------------------------------------------ step: build
def splice(host: np.ndarray, h_cut: tuple[int, int], h_core: tuple[int, int], donor: np.ndarray,
           d_cut: tuple[int, int], d_core: tuple[int, int], fade: int) -> np.ndarray:
    """Replace host[h_cut] by donor[d_cut], with raised-cosine cross-fades of `fade` samples at both joins.
    The donor segment is scaled so its word core has the host word core's RMS level. Pasting a word back
    into its own recording returns the original audio."""
    a_h, b_h = h_cut
    a_d, b_d = d_cut
    f = min(fade, a_h, a_d, len(host) - b_h, len(donor) - b_d)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)) + 1e-9)  # noqa: E731
    g = rms(host[h_core[0]:h_core[1]]) / rms(donor[d_core[0]:d_core[1]])
    seg = donor[a_d - f:b_d + f] * g
    pre, post = host[:a_h], host[b_h:]
    if f == 0:
        return np.concatenate([pre, seg, post]).astype(np.float32)
    w = 0.5 - 0.5 * np.cos(np.pi * (np.arange(f) + 0.5) / f)       # fade-in; fade-out = 1 - w
    out = np.concatenate([pre[:-f], pre[-f:] * (1 - w) + seg[:f] * w, seg[f:-f],
                          seg[-f:] * (1 - w) + post[:f] * w, post[f:]])
    return out.astype(np.float32)


def choose_slots(cfg, A, man_l2, man_n, flags, o, rep):
    """Slots with a canonical L2 donor, a native donor, two other native hosts and two other L2 hosts."""
    seed = cfg.seed
    ok = A[((A.end - A.start) >= o["min_word_s"]) & (A.word.str.len() >= o["min_chars"])]
    sid = pd.concat([man_l2[["utt_id", "speaker_id", "sentence_id"]].assign(grp="L"),
                     man_n[["utt_id", "speaker_id", "sentence_id"]].assign(grp="N")])
    ok = ok.merge(sid, on="utt_id")
    ok["dev"] = [flags.get((u, i), np.nan) for u, i in zip(ok.utt_id, ok.ref_idx)]
    don_L = ok[(ok.grp == "L") & (ok.dev == 0)]
    by_key = {k: g for k, g in ok.groupby(["sentence_id", "ref_idx"])}
    don_L = don_L.assign(_h=[hash_unit("splice-slot", seed, u, i) for u, i in zip(don_L.utt_id, don_L.ref_idx)])
    per_spk = max(1, o["n_slots"] // max(1, don_L.speaker_id.nunique()))
    rows = []
    for _, d in don_L.sort_values("_h").groupby("speaker_id"):
        n = 0
        for r in d.itertuples():
            if n >= per_spk:
                break
            g = by_key.get((r.sentence_id, r.ref_idx))
            if g is None:
                continue
            nat = g[g.grp == "N"].drop_duplicates("speaker_id")
            l2 = g[(g.grp == "L") & (g.speaker_id != r.speaker_id)].drop_duplicates("speaker_id")
            if len(nat) < 3 or len(l2) < 2:
                continue
            nat = nat.assign(_h=[hash_unit("splice-n", seed, r.utt_id, s) for s in nat.speaker_id]).sort_values("_h")
            l2 = l2.assign(_h=[hash_unit("splice-l", seed, r.utt_id, s) for s in l2.speaker_id]).sort_values("_h")
            rows.append({"slot": len(rows), "sentence_id": r.sentence_id, "ref_idx": r.ref_idx, "word": r.word,
                         "L_donor": r.utt_id, "N_donor": nat.utt_id.iloc[0],
                         "N_hosts": list(nat.utt_id.iloc[1:3]), "L_hosts": list(l2.utt_id.iloc[:2])})
            n += 1
    S = pd.DataFrame(rows)
    rep.add("Slots", f"{len(S)} slots from {S.L_donor.str.split('/').str[1].nunique() if len(S) else 0} non-native "
                     f"donor speakers ({per_spk} per speaker requested); words of at least {o['min_chars']} letters "
                     f"and {o['min_word_s']} s.")
    return S


_G: dict = {}


def _init(g):
    _G.update(g)


def _audio(utt):
    if utt not in _G["cache"]:
        p, s, e = _G["paths"][utt]
        _G["cache"][utt] = load_audio(p, s, e).astype(np.float64)
        if len(_G["cache"]) > 64:
            _G["cache"].pop(next(iter(_G["cache"])))
    return _G["cache"][utt]


def _make(job):
    uid, host, donor, ref_idx, out = job
    if os.path.exists(out) and not _G["rebuild"]:
        return uid, True
    T = _G["times"]
    hx, dx = _audio(host), _audio(donor)
    ht, dt = T[(host, ref_idx)], T[(donor, ref_idx)]
    s2 = lambda t: int(round(t * SR))  # noqa: E731
    y = splice(hx, (s2(ht[2]), s2(ht[3])), (s2(ht[0]), s2(ht[1])), dx, (s2(dt[2]), s2(dt[3])),
               (s2(dt[0]), s2(dt[1])), int(FADE_S * SR))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out + ".tmp.wav", y, SR, subtype="FLOAT")
    os.replace(out + ".tmp.wav", out)
    return uid, False


def word_time_table(cfg, o):
    """Word times keyed by the utterance ids the splices use, plus the manifests.
    Native audio comes from the recording-matched copy (Stage 9); its word times are those of the original
    recording, because the copy keeps the timing (same length, linear-phase filter). Copy ids are
    "<copy corpus>/<speaker>/<file>" for original "<original corpus>/<speaker>/<file>"."""
    A = pd.read_parquet(sdir(cfg) / "alignments.parquet")
    man_l2 = load_manifest(cfg.paths, "l2arctic")
    man_n = load_manifest(cfg.paths, o["native_corpus"])
    A_l2 = A[A.corpus == "l2arctic"]
    A_n = A[A.corpus == o["native_align_corpus"]].copy()
    A_n["utt_id"] = o["native_corpus"] + "/" + A_n.utt_id.str.split("/", n=1).str[1]
    A_n = A_n[A_n.utt_id.isin(set(man_n.utt_id))]
    return pd.concat([A_l2, A_n], ignore_index=True), man_l2, man_n


def step_build(cfg, rep, args):
    o = opts(cfg)
    A2, man_l2, man_n = word_time_table(cfg, o)
    man_na = load_manifest(cfg.paths, o["native_align_corpus"])
    chk = man_n.head(20).merge(man_na.assign(utt_id=o["native_corpus"] + "/" + man_na.utt_id.str.split("/", n=1).str[1]),
                               on="utt_id", suffixes=("", "_orig"))
    same_len = [sf.info(a).frames * SR // sf.info(a).samplerate == len(load_audio(b, sb, eb))
                for a, b, sb, eb in zip(chk.audio_path, chk.audio_path_orig, chk.start_s_orig, chk.end_s_orig)]
    rep.check("matched copies have the original length (so the original word times apply)",
              len(same_len) > 0 and all(same_len), f"{sum(same_len)} of {len(same_len)} checked")
    refn = pd.Series({u: " ".join(split_reference(t, "l2arctic")[0]) for u, t in zip(man_l2.utt_id, man_l2.ref_text)})
    ann = man_l2[man_l2.has_phone_annotation.fillna(False).astype(bool)]
    flags, n_fail = s8.deviant_flags(ann, refn)
    rep.check("annotations read", n_fail == 0 and len(flags) > 0, f"{len(flags)} words, {n_fail} files failed")
    S = choose_slots(cfg, A2, man_l2, man_n, flags, o, rep)
    if S.empty:
        rep.check("slots found", False, "no slot has enough donors and hosts")
        return

    # one job per spliced recording
    root = cfg.paths.outputs / "derived_audio" / "splice"
    jobs, design = [], []
    for s in S.itertuples():
        for dk, donor in (("L", s.L_donor), ("N", s.N_donor)):
            hosts = [("self", donor)] + [(f"N{k + 1}", h) for k, h in enumerate(s.N_hosts)] + \
                    [(f"L{k + 1}", h) for k, h in enumerate(s.L_hosts)]
            for hk, host in hosts:
                uid = f"splice/s{s.slot:05d}_{dk}_{hk}"
                jobs.append((uid, host, donor, int(s.ref_idx), str(root / f"s{s.slot:05d}_{dk}_{hk}.wav")))
                design.append({"utt_id": uid, "slot": s.slot, "word_src": dk, "host_type": hk[0] if hk != "self"
                               else "self", "host_utt": host, "donor_utt": donor, "ref_idx": int(s.ref_idx),
                               "word": s.word, "sentence_id": s.sentence_id})
    D = pd.DataFrame(design)
    paths = {}
    for m in (man_l2, man_n):
        paths.update({u: (p, a, b) for u, p, a, b in zip(m.utt_id, m.audio_path, m.start_s, m.end_s)})
    times = {(u, i): (a, b, c, d) for u, i, a, b, c, d in
             zip(A2.utt_id, A2.ref_idx, A2.start, A2.end, A2.cut_start, A2.cut_end)}
    g = {"paths": paths, "times": times, "cache": {}, "rebuild": args.rebuild}
    workers = max(1, int(os.environ.get("AES_WORKERS", os.cpu_count() or 2)))
    jobs.sort(key=lambda j: j[1])                                   # host order: better audio caching
    with Pool(workers, initializer=_init, initargs=(g,)) as p:
        res = p.map(_make, jobs, chunksize=32)
    n_skip = sum(1 for _, sk in res if sk)

    # manifest: one row per spliced recording, text and speaker of the host
    hm = pd.concat([man_l2, man_n]).set_index("utt_id")
    M = D[["utt_id", "host_utt"]].copy()
    M["audio_path"] = [str(root / (u.split("/", 1)[1] + ".wav")) for u in M.utt_id]
    M["speaker_id"] = ["host_" + str(hm.loc[h, "speaker_id"]) for h in M.host_utt]
    M["ref_text"] = [hm.loc[h, "ref_text"] for h in M.host_utt]
    M["sentence_id"] = [hm.loc[h, "sentence_id"] for h in M.host_utt]
    M["native"] = [bool(hm.loc[h, "native"]) for h in M.host_utt]
    M["split"] = "development"
    M = finalize(M.drop(columns="host_utt"), "splice")
    M.to_parquet(cfg.paths.manifests / "splice.parquet", index=False)
    write_table(D, sdir(cfg) / "design")
    write_table(S.assign(N_hosts=S.N_hosts.astype(str), L_hosts=S.L_hosts.astype(str)), sdir(cfg) / "slots")
    rep.add("Output", f"{len(D)} spliced recordings ({len(D) - n_skip} written now) in `{root}`; manifest "
                      f"`{cfg.paths.manifests / 'splice.parquet'}`; design `{sdir(cfg) / 'design.parquet'}`.")
    # self-splices must reproduce the original audio
    chk = [j for j in jobs if j[0].endswith("_self")][:20]
    diffs = []
    for uid, host, _, _, out in chk:
        y, _ = sf.read(out)
        p, a, b = paths[host]
        x = load_audio(p, a, b)
        diffs.append(float(np.max(np.abs(y[:len(x)] - x))) if len(y) == len(x) else 1.0)
    rep.check("pasting a word back into its own recording reproduces the original audio",
              max(diffs) < 1e-4, f"max abs difference {max(diffs):.2e} over {len(diffs)} recordings")


# ------------------------------------------------------------------ step: analyze
def boot_cells(T: pd.DataFrame, nb: int, seed: int):
    """Two-level bootstrap: non-native donor speakers, then their slots."""
    spk = T.groupby("L_spk").slot.apply(lambda s: s.unique()).to_dict()
    keys = sorted(spk)
    idx = {s: g.index.to_numpy() for s, g in T.groupby("slot")}
    rng = np.random.default_rng(seed)
    for _ in range(nb):
        parts = []
        for k in rng.integers(0, len(keys), len(keys)):
            sl = spk[keys[k]]
            for j in rng.integers(0, len(sl), len(sl)):
                parts.append(idx[sl[j]])
        yield T.loc[np.concatenate(parts)]


def effects(T: pd.DataFrame) -> dict:
    c = T.groupby(["word_src", "host_type"]).err.mean()
    g = lambda w, h: float(c.get((w, h), np.nan))  # noqa: E731
    LL, LN, NL, NN, Ls, Ns = g("L", "L"), g("L", "N"), g("N", "L"), g("N", "N"), g("L", "self"), g("N", "self")
    tot = LL - NN
    ce = ((LL - LN) + (NL - NN)) / 2
    we = ((LN - NN) + (LL - NL)) / 2
    return {"LL": LL, "LN": LN, "NL": NL, "NN": NN, "L_self": Ls, "N_self": Ns,
            "CE_L": LL - LN, "CE_N": NL - NN, "WE_N": LN - NN, "WE_L": LL - NL,
            "CE": ce, "WE": we, "total": tot, "context_share": ce / tot if tot else np.nan,
            "penalty_unspliced": Ls - Ns, "splice_cost_N": NN - Ns, "splice_cost_L": LL - Ls}


def cut_level(x: np.ndarray, cuts, win_s: float = FADE_S, frame_s: float = 0.02) -> list[float]:
    """Loudness at each cut point on a 0-1 scale: 0 = the recording's background level (10th percentile of
    20 ms frame levels), 1 = its speech level (95th percentile). Measured over the cross-fade window
    (cut +- win_s). Low values mean the cut falls in a pause; high values mean it cuts through speech.
    Scaling by each recording's own background keeps it fair across recordings with different noise."""
    fl, hop = int(frame_s * SR), int(frame_s * SR) // 2
    db = lambda v: 10 * np.log10(np.mean(v ** 2) + 1e-12)  # noqa: E731
    fr = np.array([db(x[i:i + fl]) for i in range(0, max(1, len(x) - fl + 1), hop)])
    lo, hi = np.percentile(fr, 10), np.percentile(fr, 95)
    w = int(win_s * SR)
    out = []
    for c in cuts:
        k = int(round(c * SR))
        seg = x[max(0, k - w):min(len(x), k + w)]
        out.append(float(np.clip((db(seg) - lo) / max(hi - lo, 1e-6), 0, 1.5)) if len(seg) else np.nan)
    return out


def _cut_levels_job(job):
    path, a, b, items = job
    x = load_audio(path, a, b).astype(np.float64)
    return [(u, i, *cut_level(x, (cs, ce))) for u, i, cs, ce in items]


def cut_levels(cfg, D: pd.DataFrame, o) -> pd.DataFrame:
    """Loudness at both cut points of every (recording, word) a splice cut out of or into."""
    A2, man_l2, man_n = word_time_table(cfg, o)
    need = pd.concat([D[["host_utt", "ref_idx"]].rename(columns={"host_utt": "utt_id"}),
                      D[["donor_utt", "ref_idx"]].rename(columns={"donor_utt": "utt_id"})]).drop_duplicates()
    T = need.merge(A2[["utt_id", "ref_idx", "cut_start", "cut_end"]], on=["utt_id", "ref_idx"], how="left")
    paths = {}
    for m in (man_l2, man_n):
        paths.update({u: (p, a, b) for u, p, a, b in zip(m.utt_id, m.audio_path, m.start_s, m.end_s)})
    jobs = [(*paths[u], list(zip(g.utt_id, g.ref_idx, g.cut_start, g.cut_end)))
            for u, g in T.dropna().groupby("utt_id") if u in paths]
    workers = max(1, int(os.environ.get("AES_WORKERS", os.cpu_count() or 2)))
    with Pool(workers) as p:
        res = p.map(_cut_levels_job, jobs, chunksize=16)
    return pd.DataFrame([r for rr in res for r in rr], columns=["utt_id", "ref_idx", "q_start", "q_end"])


def prefix_ok(ref: pd.DataFrame, D: pd.DataFrame) -> np.ndarray:
    """True where every word before the target was recognized correctly, so no earlier error can carry over.
    Uses Stage 8's prefix_clean (which also rules out insertions) for hit and sub targets; for a deleted
    target, all earlier reference words must be hits."""
    R = ref[ref.utt_id.isin(set(D.utt_id))]
    bad = R[R.status != "hit"].groupby("utt_id").ref_idx.min()     # first reference word not recognized
    pc = R.set_index(["utt_id", "ref_idx"]).prefix_clean if "prefix_clean" in R else None
    st = R.set_index(["utt_id", "ref_idx"]).status
    out = []
    for u, t in zip(D.utt_id, D.ref_idx):
        clean_before = bad.get(u, np.inf) >= t
        if pc is not None and st.get((u, t)) in ("hit", "sub"):
            out.append(bool(pc.get((u, t), False)) and clean_before)
        else:
            out.append(bool(clean_before))
    return np.array(out)


def effects_table(T: pd.DataFrame, nb: int, seed: int) -> pd.DataFrame:
    pt = effects(T)
    dist = pd.DataFrame([effects(b) for b in boot_cells(T.reset_index(drop=True), nb, seed)])
    rows = []
    for k, v in pt.items():
        d = dist[k].dropna()
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan
        rows.append({"quantity": k, "estimate": v, "ci_lo": d.quantile(0.025) if len(d) else np.nan,
                     "ci_hi": d.quantile(0.975) if len(d) else np.nan, "p_boot": p})
    return pd.DataFrame(rows)


def _fmt(R: pd.DataFrame, k: str) -> str:
    r = R.set_index("quantity").loc[k]
    return f"{r.estimate:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"


def adjusted_effects(T: pd.DataFrame) -> dict:
    """Linear model on the spliced recordings: err ~ cell + loudness at the host cuts + loudness at the donor
    cuts. The cell coefficients give the word and context effects at equal cut loudness."""
    S = T[(T.host_type != "self") & T.q_host.notna() & T.q_donor.notna()]
    cell = S.word_src + S.host_type
    X = np.column_stack([np.ones(len(S)), cell == "LN", cell == "NL", cell == "NN", S.q_host, S.q_donor]).astype(float)
    b = np.linalg.lstsq(X, S.err.to_numpy(float), rcond=None)[0]
    LL, LN, NL, NN = 0.0, b[1], b[2], b[3]                            # relative to LL; differences are exact
    return {"CE_adj": ((LL - LN) + (NL - NN)) / 2, "WE_adj": ((LN - NN) + (LL - NL)) / 2,
            "coef_q_host": b[4], "coef_q_donor": b[5]}


def l1_table(D: pd.DataFrame, l1: dict) -> pd.DataFrame:
    """One row per (slot, accented host): the error of the non-native word and of the native word pasted into
    that same host, and whether the host speaker shares the non-native donor's first language."""
    H = D[D.host_type == "L"]
    P = H.pivot_table(index=["slot", "host_utt"], columns="word_src", values="err", aggfunc="mean").dropna()
    don = D[(D.word_src == "L") & (D.host_type == "self")].drop_duplicates("slot").set_index("slot").donor_utt
    P = P.reset_index()
    P["same_l1"] = [l1.get(don.get(sl)) is not None and l1.get(don.get(sl)) == l1.get(h)
                    for sl, h in zip(P.slot, P.host_utt)]
    P["d"] = P.L - P.N
    P["L_spk"] = [str(don.get(sl, "")).split("/")[1] if "/" in str(don.get(sl, "")) else "" for sl in P.slot]
    return P


def l1_stats(P: pd.DataFrame) -> dict:
    sm, df = P[P.same_l1], P[~P.same_l1]
    return {"LL_same": sm.L.mean(), "LL_diff": df.L.mean(), "LL_same_minus_diff": sm.L.mean() - df.L.mean(),
            "gap_same": sm.d.mean(), "gap_diff": df.d.mean(), "gap_same_minus_diff": sm.d.mean() - df.d.mean()}


def boot_stats(T: pd.DataFrame, fn, nb: int, seed: int) -> pd.DataFrame:
    pt = fn(T)
    dist = pd.DataFrame([fn(b) for b in boot_cells(T.reset_index(drop=True), nb, seed)])
    rows = []
    for k, v in pt.items():
        d = dist[k].dropna()
        p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan
        rows.append({"quantity": k, "estimate": v, "ci_lo": d.quantile(0.025) if len(d) else np.nan,
                     "ci_hi": d.quantile(0.975) if len(d) else np.nan, "p_boot": p})
    return pd.DataFrame(rows)


def robustness(cfg, rep, D: pd.DataFrame, ref: pd.DataFrame, R_all: pd.DataFrame, nb: int, o) -> dict:
    """Check 1: are the effects made by bad cuts? Check 2: is the context effect error carry-over?"""
    thr = float(o.get("quiet_cut", 0.3))
    out, rows = {}, []
    def add(name, T, note):  # noqa: E306
        if T.groupby(["word_src", "host_type"]).size().reindex(
                [(w, h) for w in "LN" for h in ("L", "N", "self")]).fillna(0).min() < 30:
            rows.append({"subset": name, "n_slots": T.slot.nunique(), "n": len(T), "note": "too few words"})
            return None
        R = effects_table(T, nb, cfg.seed)
        r = R.set_index("quantity")
        rows.append({"subset": name, "n_slots": T.slot.nunique(), "n": len(T),
                     **{f"{k}{s}": r.loc[k, c] for k in ("CE", "WE", "context_share", "splice_cost_N",
                                                          "splice_cost_L", "penalty_unspliced")
                        for s, c in (("", "estimate"), ("_lo", "ci_lo"), ("_hi", "ci_hi"))}, "note": note})
        write_table(R, rep.dir / f"effects_{name}")
        return R

    # ---- check 1: cut quality
    try:
        Q = cut_levels(cfg, D, o)
    except Exception as e:  # noqa: BLE001
        rep.add("Check 1: cut quality", f"not run: {e}")
        Q = None
    if Q is not None and len(Q):
        write_table(Q, rep.dir / "cut_levels")
        Q["grp"] = np.where(Q.utt_id.str.startswith("l2arctic/"), "L", "N")
        Ql = Q.melt(id_vars=["utt_id", "ref_idx", "grp"], value_vars=["q_start", "q_end"], value_name="q")
        by = Ql.groupby("grp").q.agg(median="median", p90=lambda v: v.quantile(0.9),
                                     share_quiet=lambda v: (v <= thr).mean())
        qd = {(u, i): max(a, b) for u, i, a, b in zip(Q.utt_id, Q.ref_idx, Q.q_start, Q.q_end)}
        qmax = lambda u, i: qd.get((u, i), np.nan)  # noqa: E731
        D = D.copy()
        D["q_host"] = [qmax(h, i) for h, i in zip(D.host_utt, D.ref_idx)]
        D["q_donor"] = [qmax(d, i) for d, i in zip(D.donor_utt, D.ref_idx)]
        D["q_rec"] = D[["q_host", "q_donor"]].max(axis=1, skipna=False)
        D["slot_q"] = D.groupby("slot").q_rec.transform("max")
        sp = D[D.host_type != "self"]
        eq = sp.assign(quiet=sp.q_rec <= thr).groupby(["word_src", "host_type", "quiet"]).err.agg(["size", "mean"])
        rep.add("Check 1: cut quality",
                f"Loudness at the cut points, on a 0-1 scale where 0 is the recording's background and 1 its "
                f"speech level. A cut counts as quiet at <= {thr}. Non-native recordings: median "
                f"{by.loc['L', 'median']:.2f}, 90th percentile {by.loc['L', 'p90']:.2f}, "
                f"{by.loc['L', 'share_quiet']:.0%} of cuts quiet. Native recordings: median "
                f"{by.loc['N', 'median']:.2f}, 90th percentile {by.loc['N', 'p90']:.2f}, "
                f"{by.loc['N', 'share_quiet']:.0%} of cuts quiet.")
        rep.add_table("Error of the pasted word by cut quality (spliced recordings only)",
                      eq.reset_index().rename(columns={"size": "n", "mean": "err"}).round(4),
                      note="quiet = all four cut points of the recording (two in the host, two in the donor) are quiet. "
                           "If loud cuts have clearly higher error, cut quality matters for these results.")
        out["cut_quality"] = by.reset_index().to_dict("records")
        RA = boot_stats(D, adjusted_effects, nb, cfg.seed)
        write_table(RA, rep.dir / "effects_loudness_adjusted")
        ra = RA.set_index("quantity")
        f = lambda k: f"{ra.loc[k, 'estimate']:+.4f} [{ra.loc[k, 'ci_lo']:+.4f}, {ra.loc[k, 'ci_hi']:+.4f}]"  # noqa: E731
        rep.add("Check 1b: effects at equal cut loudness (all slots)",
                f"A linear model of the pasted word's error on the cell plus the loudness at the host's cuts and at "
                f"the donor's cuts (the louder of each pair), over all spliced recordings. At equal cut loudness: "
                f"context effect {f('CE_adj')}, word effect {f('WE_adj')} (unadjusted: CE {_fmt(R_all, 'CE')}, "
                f"WE {_fmt(R_all, 'WE')}). Change in error per unit of loudness (0 = background, 1 = speech): "
                f"host cuts {f('coef_q_host')}, donor cuts {f('coef_q_donor')}. If the adjusted effects match the "
                f"unadjusted ones, cut placement does not explain them.")
        out["loudness_adjusted"] = RA.to_dict("records")
        for t in sorted({0.2, thr, 0.4}):
            add(f"quiet_slots_{t:g}", D[D.slot_q <= t],
                f"slots whose every cut (all 10 recordings) is at or below {t:g}")
    # ---- check 2: carry-over of earlier errors
    D = D.copy()
    D["prefix_ok"] = prefix_ok(ref, D)
    pre = D.groupby(["word_src", "host_type"]).prefix_ok.mean()
    add("prefix_clean", D[D.prefix_ok], "recordings in which every word before the target was recognized correctly")
    if "slot_q" in D:
        add(f"prefix_clean_and_quiet_{thr:g}", D[D.prefix_ok & (D.slot_q <= thr)], "both restrictions together")
    S = pd.DataFrame(rows)
    if len(S):
        write_table(S, rep.dir / "robustness")
        cols = [c for c in ["subset", "n_slots", "n", "CE", "CE_lo", "CE_hi", "WE", "WE_lo", "WE_hi",
                            "context_share", "splice_cost_N", "splice_cost_L", "note"] if c in S]
        rep.add_table("Effects under each restriction", S[cols].round(4),
                      note="CE = context effect, WE = word effect, with 95% intervals. All words: CE "
                           f"{_fmt(R_all, 'CE')}, WE {_fmt(R_all, 'WE')}. Restricting to recordings with a clean "
                           "prefix selects the easier recordings, more so in accented hosts, so it tends to "
                           "shrink CE: a CE that survives it is conservative.")
    rep.add("Check 2: carry-over",
            "Share of recordings in which every word before the target was recognized correctly, by cell: "
            + ", ".join(f"{w}{h if h != 'self' else ' self'} {v:.0%}" for (w, h), v in pre.items()) + ".")
    # ---- check 3: does an accented word do better in a host with the same first language?
    try:
        m2 = load_manifest(cfg.paths, "l2arctic")
        l1 = dict(zip(m2.utt_id, m2.first_language))
        P = l1_table(D, l1)
        n_same = int(P.same_l1.sum())
        k_min = int(o.get("min_l1_pairs", 30))
        if n_same >= k_min and (~P.same_l1).sum() >= k_min:
            RL = boot_stats(P, l1_stats, nb, cfg.seed)
            write_table(RL, rep.dir / "same_l1")
            rl = RL.set_index("quantity")
            g = lambda k: f"{rl.loc[k, 'estimate']:+.4f} [{rl.loc[k, 'ci_lo']:+.4f}, {rl.loc[k, 'ci_hi']:+.4f}]"  # noqa: E731
            sig = rl.loc["gap_same_minus_diff"]
            rep.add("Check 3: same first language",
                    f"Accented hosts that share the non-native donor's first language: {n_same} of {len(P)} "
                    f"(slot, host) pairs. Error of the non-native word: same first language "
                    f"{rl.loc['LL_same', 'estimate']:.4f}, different {rl.loc['LL_diff', 'estimate']:.4f} "
                    f"(difference {g('LL_same_minus_diff')}). The same host also received the native word, so the "
                    f"fair comparison is the non-native minus native error in the same host: "
                    f"{rl.loc['gap_same', 'estimate']:+.4f} with the same first language, "
                    f"{rl.loc['gap_diff', 'estimate']:+.4f} with a different one; difference {g('gap_same_minus_diff')}. "
                    + ("A host with the same first language helps the accented word: the model benefits when the "
                       "surrounding speech matches the word's accent." if sig.ci_hi < 0 else
                       "A host with the same first language hurts the accented word." if sig.ci_lo > 0 else
                       "No clear difference: sharing the first language does not measurably help the accented word "
                       "with this many cases."))
            out["same_l1"] = RL.to_dict("records")
        else:
            rep.add("Check 3: same first language", f"too few cases ({n_same} same-language pairs)")
    except Exception as e:  # noqa: BLE001
        rep.add("Check 3: same first language", f"not run: {e}")
    # verdict
    sd = S.set_index("subset") if len(S) else pd.DataFrame()
    lines = []
    qn = f"quiet_slots_{thr:g}"
    if qn in sd.index and "CE" in sd and pd.notna(sd.loc[qn].get("CE")):
        q = sd.loc[qn]
        lines.append(f"Cut quality: in slots where every cut is quiet ({int(q.n_slots)} slots), CE = {q.CE:+.4f} "
                     f"[{q.CE_lo:+.4f}, {q.CE_hi:+.4f}] and WE = {q.WE:+.4f} [{q.WE_lo:+.4f}, {q.WE_hi:+.4f}]; "
                     f"splice cost N {q.splice_cost_N:+.4f}, L {q.splice_cost_L:+.4f}. "
                     + ("The context effect survives clean cuts." if q.CE_lo > 0 else
                        "The context effect is not clearly above zero with clean cuts."))
    if "prefix_clean" in sd.index and "CE" in sd and pd.notna(sd.loc["prefix_clean"].get("CE")):
        q = sd.loc["prefix_clean"]
        lines.append(f"Carry-over: with every earlier word correct, CE = {q.CE:+.4f} [{q.CE_lo:+.4f}, "
                     f"{q.CE_hi:+.4f}]. " + ("The context effect is not just earlier errors carrying over."
                                             if q.CE_lo > 0 else
                                             "The context effect is not clearly above zero once earlier errors "
                                             "are excluded, so carry-over may explain much of it."))
    if lines:
        rep.add("Robustness verdict", " ".join(lines))
    out["robustness"] = S.to_dict("records")
    return out


def step_analyze(cfg, rep, args):
    nb = args.n_boot or cfg.probes["n_boot"]
    D = pd.read_parquet(sdir(cfg) / "design.parquet")
    man = load_manifest(cfg.paths, "splice")
    man["spk"] = man.corpus + ":" + man.speaker_id.astype(str)
    ref, _, _ = s8.reference_table(cfg, man)
    st = ref.set_index(["utt_id", "ref_idx"]).status
    D["status"] = [st.get((u, i), np.nan) for u, i in zip(D.utt_id, D.ref_idx)]
    rep.check("every spliced recording was decoded", D.status.notna().all(),
              f"{int(D.status.isna().sum())} of {len(D)} missing")
    D = D[D.status.notna()].copy()
    D["err"] = (D.status != "hit").astype(float)
    ctx = ref.merge(D[["utt_id", "ref_idx"]].rename(columns={"ref_idx": "t"}), on="utt_id")
    ctx = ctx[ctx.ref_idx != ctx.t]
    D = D.merge(ctx.assign(e=(ctx.status != "hit").astype(float)).groupby("utt_id").e.mean()
                .rename("context_err").reset_index(), on="utt_id", how="left")
    D["L_spk"] = D.groupby("slot").donor_utt.transform(lambda s: [x for x in s if x.startswith("l2arctic/")][0]
                                                        .split("/")[1])
    D = D.reset_index(drop=True)

    pt = effects(D)
    R = effects_table(D, nb, cfg.seed)
    write_table(R, rep.dir / "effects")
    cells = D.groupby(["word_src", "host_type"]).agg(n=("err", "size"), err=("err", "mean"),
                                                     context_err=("context_err", "mean")).reset_index()
    write_table(cells, rep.dir / "cells")
    rep.add_table("Error rate of the pasted word in each cell", cells.round(4),
                  note="word_src: L = correctly pronounced non-native word, N = native word. host_type: self = "
                       "pasted back into its own recording (the original audio), N = another native speaker's "
                       "recording, L = another non-native speaker's recording. context_err = error rate on the "
                       "other words of the sentence.")
    rep.add_table("Context and word effects", R.round(4),
                  note="CE_L = LL - LN and CE_N = NL - NN: the same word audio, accented minus native context. "
                       "WE_N = LN - NN and WE_L = LL - NL: non-native minus native word, same context type. "
                       "CE + WE = total = LL - NN. penalty_unspliced = L self - N self (Stage 8 on these slots). "
                       "Intervals: bootstrap over non-native donor speakers, then their slots.")
    r = R.set_index("quantity")
    ce, share = r.loc["CE"], pt["context_share"]
    if ce.ci_lo > 0 and share >= 0.5:
        v = (f"The context matters more than the word. The same word audio is recognized worse inside an accented "
             f"recording than inside a native one (CE = {ce.estimate:+.4f} [{ce.ci_lo:+.4f}, {ce.ci_hi:+.4f}]), and "
             f"the context accounts for {share:.0%} of the penalty. The model reacts to the speaker's accent, not "
             f"only to the word.")
    elif ce.ci_lo > 0:
        v = (f"Both matter. Context raises errors on the same word audio (CE = {ce.estimate:+.4f} "
             f"[{ce.ci_lo:+.4f}, {ce.ci_hi:+.4f}]) and accounts for {share:.0%} of the penalty; the rest travels with "
             f"the word.")
    elif r.loc["WE"].ci_lo > 0:
        v = ("The penalty travels with the word: a correctly pronounced non-native word is recognized worse even "
             "inside a native recording, and the context adds no clear effect. The annotations miss something in "
             "the word's own sound (for example vowel quality or timing).")
    else:
        v = "Neither the context nor the word effect is clearly different from zero with this data."
    sc = r.loc["splice_cost_N"]
    v += (f" Splice cost (native word into another native recording, minus the original): {sc.estimate:+.4f} "
          f"[{sc.ci_lo:+.4f}, {sc.ci_hi:+.4f}].")
    rep.add("Verdict", v)
    rob = robustness(cfg, rep, D, ref, R, nb, opts(cfg))
    write_json({"verdict": v, "effects": R.to_dict("records"), **rob}, rep.dir / "summary.json")

    # robustness: does the original decode of the self recordings agree with this decode?
    try:
        orig = Config(dict(cfg))
        orig["corpora"] = ["l2arctic", opts(cfg)["native_corpus"]]
        orig.pop("words_tag", None)
        w, dl, _, _ = s8.load_stage1(orig)
        o_st = {(u, i): t for u, i, t in zip(w.utt_id, w.ref_idx, w.error_type) if i >= 0}
        o_st.update({(u, i): "del" for u, i in zip(dl.utt_id, dl.ref_idx)})
        sf_ = D[D.host_type == "self"]
        same = [o_st.get((h, i)) == s for h, i, s in zip(sf_.host_utt, sf_.ref_idx, sf_.status)
                if (h, i) in o_st]
        rep.check("self recordings decode as in the original run (target word status)", np.mean(same) >= 0.97,
                  f"{np.mean(same):.3f} agreement over {len(same)} words", kind="info", blocking=False)
    except Exception as e:  # noqa: BLE001
        rep.add("Agreement with the original run", f"not checked: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["align", "build", "analyze"])
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    stage = {"align": "12_align", "build": "12_build", "analyze": "12"}[args.step]
    rep = Report(stage, cfg, title={"align": "Forced alignment for cross-splicing",
                                    "build": "Spliced recordings", "analyze": "Cross-splicing: word or context?"}[args.step])
    rep.add("Status", "**Exploratory.** See the script's docstring for the design and how to read it.")
    {"align": step_align, "build": step_build, "analyze": step_analyze}[args.step](cfg, rep, args)
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
