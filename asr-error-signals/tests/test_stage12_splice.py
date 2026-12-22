"""Stage 12 cross-splicing: forced alignment, the splice itself, the build step on a synthetic corpus,
and the analysis recovering a planted context effect."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

from aes.align.forced import ctc_viterbi, word_char_tokens, word_times

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_12_splice as s12  # noqa: E402


def _logp_for_path(path, V=10, T=None):
    T = T or len(path)
    lp = np.full((T, V), np.log(0.1 / (V - 1)))
    for t, k in enumerate(path):
        lp[t, k] = np.log(0.9)
    return lp


def test_ctc_viterbi_recovers_spans():
    # blank=0; tokens 5 6 7
    path = [0, 5, 5, 0, 6, 6, 6, 0, 0, 7, 7, 0]
    spans = ctc_viterbi(_logp_for_path(path), [5, 6, 7], 0)
    assert spans.tolist() == [[1, 2], [4, 6], [9, 10]]
    # a repeated letter needs a blank in between; two frames are too few
    assert ctc_viterbi(_logp_for_path([5, 5]), [5, 5], 0) is None
    assert ctc_viterbi(_logp_for_path([5, 0, 5]), [5, 5], 0).tolist() == [[0, 0], [2, 2]]


def test_ctc_viterbi_long_transcript():
    # more than 127 path states: the backtrack index must not overflow int8 (NumPy 2 promotion rules)
    rng = np.random.default_rng(0)
    toks = [int(k) for k in rng.integers(1, 10, 120)]
    path, spans_true = [], []
    for k in toks:
        path.append(0)
        spans_true.append([len(path), len(path) + 1])
        path += [k, k]
    path.append(0)
    spans = ctc_viterbi(_logp_for_path(path), toks, 0)
    assert spans is not None and spans.tolist() == spans_true


def test_word_times_and_cut_points():
    c2i = {"A": 5, "B": 6, "C": 7, "|": 4}
    toks, ranges = word_char_tokens(["ab", "c"], c2i)
    assert toks == [5, 6, 4, 7] and ranges == [(0, 1), (3, 3)]
    assert word_char_tokens(["ab", "1"], c2i) is None              # nothing alignable in "1"
    path = [0, 0, 5, 6, 0, 4, 0, 0, 7, 7, 0, 0]
    st, en, cs, ce = word_times(_logp_for_path(path), ["ab", "c"], c2i, 0, duration=0.24)
    assert np.allclose(st, [0.04, 0.16]) and np.allclose(en, [0.08, 0.20])
    assert np.isclose(ce[0], 0.12) and np.isclose(cs[1], 0.12)     # cut midway into the pause
    assert np.isclose(cs[0], 0.0) and np.isclose(ce[1], 0.24)


def test_splice_self_is_identity_and_foreign_is_level_matched():
    rng = np.random.default_rng(0)
    h = rng.standard_normal(16000) * 0.1
    d = rng.standard_normal(20000) * 0.5
    y = s12.splice(h, (4000, 8000), (4500, 7500), h, (4000, 8000), (4500, 7500), 160)
    assert np.allclose(y, h, atol=1e-6)
    y = s12.splice(h, (4000, 8000), (4500, 7500), d, (5000, 12000), (5500, 11500), 160)
    assert len(y) == len(h) + 3000
    core = y[4000 + 500 + 160:4000 + 6500 - 160]
    assert np.isclose(np.sqrt(np.mean(core ** 2)), np.sqrt(np.mean(h[4500:7500] ** 2)), rtol=0.1)
    assert np.allclose(y[:3800], h[:3800]) and np.allclose(y[-7800:], h[-7800:])


def test_cut_level_separates_pauses_from_speech():
    rng = np.random.default_rng(0)
    x = _tone_utt(rng, 4).astype(np.float64)           # 0.3 s tone, 0.1 s near-silence, repeated
    q = s12.cut_level(x, [0.35, 0.15, 0.75, 1.05])
    assert q[0] < 0.2 and q[2] < 0.2                   # middle of a pause
    assert q[1] > 0.8 and q[3] > 0.8                   # middle of a tone


def test_prefix_ok():
    ref = pd.DataFrame({"utt_id": ["u"] * 4, "ref_idx": [0, 1, 2, 3], "status": ["hit", "sub", "hit", "del"]})
    D = pd.DataFrame({"utt_id": ["u"] * 4, "ref_idx": [0, 1, 2, 3]})
    assert s12.prefix_ok(ref, D).tolist() == [True, True, False, False]


def _tone_utt(rng, n_words, dur=0.3):
    x = []
    for k in range(n_words):
        t = np.arange(int(dur * 16000)) / 16000
        x += [0.2 * np.sin(2 * np.pi * (200 + 30 * k) * t), 0.001 * rng.standard_normal(1600)]
    return np.concatenate(x).astype(np.float32)


def _textgrid(path, words, dur, dev_idx):
    from praatio import textgrid
    from praatio.utilities.constants import Interval
    wi, pi = [], []
    for k, w in enumerate(words):
        s, e = k * dur, k * dur + 0.3
        wi.append(Interval(s, e, w))
        pi.append(Interval(s, e, "AH,AA,s" if k in dev_idx else "AH"))
    tg = textgrid.Textgrid()
    tg.addTier(textgrid.IntervalTier("words", wi, 0, len(words) * dur))
    tg.addTier(textgrid.IntervalTier("phones", pi, 0, len(words) * dur))
    tg.save(str(path), format="short_textgrid", includeBlankSpaces=True)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    for v in ("AES_ROOT", "AES_RAW", "AES_MANIFESTS", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("AES_WORKERS", "2")
    rng = np.random.default_rng(1)
    sents = {f"s{j}": ["alpha", "bravo", "charlie", "delta", "echo"] for j in range(6)}
    texts = {f"s{j}": f"Alpha bravo charlie delta echo number{j}" for j in range(6)}
    for j in range(6):
        sents[f"s{j}"] = sents[f"s{j}"] + [f"number{j}"]
    man_dir, raw = tmp_path / "m", tmp_path / "raw"
    man_dir.mkdir()
    rows, A = {"l2arctic": [], "cmu_arctic": [], "cmu_arctic_l2chan": []}, []
    dur = 0.4
    for corpus, spks in (("l2arctic", [f"L{i}" for i in range(4)]), ("cmu_arctic", [f"n{i}" for i in range(4)])):
        for spk in spks:
            for sid, words in sents.items():
                x = _tone_utt(rng, len(words))
                if corpus == "l2arctic":
                    p = raw / "l2arctic" / spk / "wav" / f"{sid}.wav"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    (p.parent.parent / "annotation").mkdir(exist_ok=True)
                    _textgrid(p.parent.parent / "annotation" / f"{sid}.TextGrid", words, dur, {1})
                else:
                    p = raw / "cmu" / spk / f"{sid}.wav"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    pc = raw / "cmu_l2chan" / spk / f"{sid}.wav"
                    pc.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(pc, x, 16000, subtype="FLOAT")
                    rows["cmu_arctic_l2chan"].append({"utt_id": f"cmu_arctic_l2chan/{spk}/{sid}", "speaker_id": spk,
                                                      "audio_path": str(pc), "ref_text": texts[sid],
                                                      "sentence_id": sid, "split": "development", "native": True})
                sf.write(p, x, 16000, subtype="FLOAT")
                uid = f"{corpus}/{spk}/{sid}"
                rows[corpus].append({"utt_id": uid, "speaker_id": spk, "audio_path": str(p), "ref_text": texts[sid],
                                     "sentence_id": sid, "split": "development", "native": corpus != "l2arctic",
                                     "has_phone_annotation": corpus == "l2arctic",
                                     "first_language": "A" if spk in ("L0", "L1") else
                                     ("B" if corpus == "l2arctic" else "English")})
                for i, w in enumerate(words):
                    s = i * dur
                    A.append((uid, corpus, i, w, s, s + 0.3, max(0, s - 0.05), s + 0.35, len(x) / 16000))
    for c, r in rows.items():
        finalize_ = __import__("aes.data.manifest", fromlist=["finalize"]).finalize
        finalize_(pd.DataFrame(r), c).to_parquet(man_dir / f"{c}.parquet", index=False)
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump({
        "run_name": "splice_t", "model": "openai/whisper-tiny", "corpora": ["splice"], "seed": 13,
        "paths": {"root": str(tmp_path), "manifests": str(man_dir), "outputs": str(tmp_path / "o")},
        "probes": {"n_boot": 200},
        "splice": {"n_slots": 16, "min_word_s": 0.1, "min_chars": 3, "min_l1_pairs": 1}}))
    from aes.config import load_config
    cfg = load_config(cfgp)
    s12.sdir(cfg).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(A, columns=["utt_id", "corpus", "ref_idx", "word", "start", "end", "cut_start", "cut_end",
                             "utt_dur"]).to_parquet(s12.sdir(cfg) / "alignments.parquet", index=False)
    return cfg


class _Args:
    rebuild = False
    n_boot = 200


def test_build_and_analyze(corpus, monkeypatch):
    from aes.runlog import Report
    cfg = corpus
    rep = Report("12_build", cfg, title="t")
    s12.step_build(cfg, rep, _Args())
    res = {r.name: (r.passed, r.detail) for r in rep.results}
    assert all(p for p, _ in res.values()), res
    D = pd.read_parquet(s12.sdir(cfg) / "design.parquet")
    M = pd.read_parquet(cfg.paths.manifests / "splice.parquet")
    n_slots = D.slot.nunique()
    assert n_slots > 0 and len(D) == 10 * n_slots and len(M) == len(D)
    assert set(D.host_type) == {"self", "N", "L"} and all(os.path.exists(p) for p in M.audio_path)
    # every L donor word is canonical (index 1 is marked deviant in every TextGrid), and hosts differ from donors
    assert (D.ref_idx != 1).all()
    assert (D[D.host_type != "self"].host_utt != D[D.host_type != "self"].donor_utt).all()

    # plant: base 2%, +6 points in accented context, +2 points for a non-native word
    rng = np.random.default_rng(0)
    rows = []
    for r in D.itertuples():
        p = 0.02 + (0.06 if r.host_type == "L" else 0) + (0.02 if r.word_src == "L" else 0)
        rows.append({"utt_id": r.utt_id, "ref_idx": r.ref_idx, "status": "sub" if rng.random() < p else "hit"})
    ref = pd.DataFrame(rows)
    D2 = pd.concat([D.assign(_k=k) for k in range(40)])          # repeat to get enough words
    D2["utt_id"] = D2.utt_id + "_" + D2._k.astype(str)
    D2.drop(columns="_k").to_parquet(s12.sdir(cfg) / "design.parquet", index=False)
    M2 = pd.concat([M.assign(utt_id=M.utt_id + f"_{k}") for k in range(40)])
    M2.to_parquet(cfg.paths.manifests / "splice.parquet", index=False)
    stat = []
    for r in D2.itertuples():
        p = 0.02 + (0.06 if r.host_type == "L" else 0) + (0.02 if r.word_src == "L" else 0)
        stat.append({"utt_id": r.utt_id, "ref_idx": r.ref_idx, "status": "sub" if rng.random() < p else "hit"})
    ref = pd.DataFrame(stat)
    monkeypatch.setattr(s12.s8, "reference_table", lambda cfg, man: (ref, False, None))
    rep = Report("12", cfg, title="t")
    s12.step_analyze(cfg, rep, _Args())
    E = pd.read_csv(rep.dir / "effects.csv").set_index("quantity")
    assert abs(E.loc["CE", "estimate"] - 0.06) < 0.02 and E.loc["CE", "ci_lo"] > 0
    assert abs(E.loc["WE", "estimate"] - 0.02) < 0.02
    assert abs(E.loc["CE", "estimate"] + E.loc["WE", "estimate"] - E.loc["total", "estimate"]) < 1e-9
    assert "context matters more" in dict(rep.sections)["Verdict"]
    # robustness checks. Cuts fall in the pauses, except the cut before the first word, which starts at time 0
    # in the synthetic audio and so lands in the tone: only first-word slots are dropped as loud.
    # No earlier word is wrong in this plant, so the prefix-clean subset keeps everything.
    S = pd.read_csv(rep.dir / "robustness.csv").set_index("subset")
    assert {"quiet_slots_0.3", "prefix_clean"} <= set(S.index)
    assert S.loc["prefix_clean", "n"] == len(D2)
    assert abs(S.loc["prefix_clean", "CE"] - E.loc["CE", "estimate"]) < 1e-9
    assert S.loc["quiet_slots_0.3", "n"] == (D2.ref_idx != 0).sum()
    assert abs(S.loc["quiet_slots_0.3", "CE"] - 0.06) < 0.03
    assert "survives clean cuts" in dict(rep.sections)["Robustness verdict"]
    # loudness-adjusted effects: errors were planted independently of the cuts, so the adjustment changes little
    RA = pd.read_csv(rep.dir / "effects_loudness_adjusted.csv").set_index("quantity")
    assert abs(RA.loc["CE_adj", "estimate"] - 0.06) < 0.03 and abs(RA.loc["WE_adj", "estimate"] - 0.02) < 0.03
    # same first language: no planted benefit, so the check runs and finds no clear difference
    assert (rep.dir / "same_l1.csv").exists(), dict(rep.sections).get("Check 3: same first language")
    RL = pd.read_csv(rep.dir / "same_l1.csv").set_index("quantity")
    assert {"gap_same", "gap_diff", "gap_same_minus_diff"} <= set(RL.index)
    assert "Check 3: same first language" in dict(rep.sections)


def test_l1_table_and_stats():
    # one slot, non-native donor from speaker "a" (L1 X); hosts h1 (X, same) and h2 (Y, different)
    rows = [("L", "self", "l2arctic/a/s1", "l2arctic/a/s1", 0.0),
            ("L", "L", "l2arctic/h1/s1", "l2arctic/a/s1", 0.0), ("N", "L", "l2arctic/h1/s1", "n/x/s1", 0.0),
            ("L", "L", "l2arctic/h2/s1", "l2arctic/a/s1", 1.0), ("N", "L", "l2arctic/h2/s1", "n/x/s1", 0.0)]
    D = pd.DataFrame(rows, columns=["word_src", "host_type", "host_utt", "donor_utt", "err"]).assign(slot=0)
    l1 = {"l2arctic/a/s1": "X", "l2arctic/h1/s1": "X", "l2arctic/h2/s1": "Y"}
    P = s12.l1_table(D, l1)
    assert P.set_index("host_utt").same_l1.to_dict() == {"l2arctic/h1/s1": True, "l2arctic/h2/s1": False}
    st = s12.l1_stats(P)
    assert st["gap_same"] == 0.0 and st["gap_diff"] == 1.0 and st["gap_same_minus_diff"] == -1.0
