"""Stage 9 recording-matching control: the signal steps do what they claim, and a full build on a
tiny synthetic pair of corpora produces a matched copy that measures like the target."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from scipy.signal import fftconvolve, lfilter

from aes.data.audio import SR, snr_estimate

# imported by name (not from a file spec) so worker processes can find it under "spawn" too
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_9_channel_control as s9  # noqa: E402


def speechlike(rng, seconds=3.0, tilt=0.95, noise_db=-60, gain=0.1):
    """Bursts of filtered noise (syllable-like on/off envelope) plus a steady noise floor."""
    n = int(seconds * SR)
    src = lfilter([1.0], [1.0, -tilt], rng.standard_normal(n))
    env = (np.sin(2 * np.pi * 3.0 * np.arange(n) / SR) > 0).astype(float)
    env = np.convolve(env, np.ones(400) / 400, mode="same")
    x = gain * src / np.abs(src).max() * env
    return (x + 10 ** (noise_db / 20) * rng.standard_normal(n)).astype(np.float32)


def test_eq_moves_spectrum_toward_target():
    rng = np.random.default_rng(0)
    src = [s9.measure(speechlike(rng, tilt=0.5))["speech"] for _ in range(6)]
    tgt = [s9.measure(speechlike(rng, tilt=0.97))["speech"] for _ in range(6)]
    sdb, tdb = s9.ltas_db(src), s9.ltas_db(tgt)
    h, g = s9.eq_filter(sdb, tdb)
    assert np.abs(g).max() <= s9.MAX_GAIN_DB + 1e-9
    out = [s9.measure(fftconvolve(speechlike(rng, tilt=0.5), h, mode="same"))["speech"] for _ in range(6)]
    odb = s9.ltas_db(out)

    def dist(a, b):
        d = (a - b)[s9.BAND]
        return np.sqrt(np.mean((d - d.mean()) ** 2))
    assert dist(odb, tdb) < 0.5 * dist(sdb, tdb)


def test_noise_reaches_target_snr_and_never_cleans():
    rng = np.random.default_rng(1)
    x = speechlike(rng, noise_db=-80).astype(np.float64)
    noise = rng.standard_normal(len(x))
    for target in (35.0, 25.0, 15.0):
        y, g = s9.add_noise_to_snr(x, noise, target)
        assert g > 0 and abs(snr_estimate(y) - target) < 1.0
    noisy = speechlike(rng, noise_db=-25).astype(np.float64)
    y, g = s9.add_noise_to_snr(noisy, noise, snr_estimate(noisy) + 10)   # target cleaner than input
    assert g == 0 and np.array_equal(y, noisy)


def test_set_level():
    rng = np.random.default_rng(2)
    x = speechlike(rng).astype(np.float64)
    y, clipped = s9.set_level(x, -30.0)
    assert not clipped and abs(s9.measure(y)["level"] + 30.0) < 0.2
    y, clipped = s9.set_level(x, 10.0)        # would clip: peak-limited instead
    assert clipped and np.abs(y).max() <= 0.99 + 1e-9


@pytest.mark.parametrize("workers", ["2"])
def test_build_end_to_end(tmp_path, monkeypatch, workers):
    from aes.config import load_config
    from aes.data.manifest import finalize
    from aes.runlog import Report

    rng = np.random.default_rng(3)
    raw, man_dir = tmp_path / "raw", tmp_path / "manifests"
    man_dir.mkdir()
    for corpus, tilt, noise_db, gain, native in (("l2arctic", 0.97, -38, 0.05, False),
                                                  ("cmu_arctic", 0.6, -75, 0.3, True)):
        rows = []
        for spk in ("A", "B", "C"):
            for k in range(8):
                p = raw / corpus / spk / f"u{k}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(p, speechlike(rng, tilt=tilt, noise_db=noise_db, gain=gain), SR)
                rows.append({"utt_id": f"{corpus}/{spk}/u{k}", "speaker_id": spk, "audio_path": str(p),
                             "ref_text": "author of the danger trail", "sentence_id": f"s{k}",
                             "split": "development", "native": native, "duration_s": 3.0})
        finalize(pd.DataFrame(rows), corpus).to_parquet(man_dir / f"{corpus}.parquet", index=False)
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "run_name": "t9", "model": "openai/whisper-base", "corpora": ["l2arctic", "cmu_arctic_l2chan"],
        "seed": 13, "paths": {"root": str(tmp_path), "raw": str(raw), "manifests": str(man_dir),
                              "outputs": str(tmp_path / "out")},
        "control": {"base_run": "x", "source_corpus": "cmu_arctic", "target_corpus": "l2arctic",
                    "n_reference_utts": 24}}))
    monkeypatch.setenv("AES_WORKERS", workers)
    for v in ("AES_ROOT", "AES_RAW", "AES_MANIFESTS", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    cfg = load_config(cfg_path)
    rep = Report("9_build", cfg, title="t")

    class A:
        rebuild = False
    s9.step_build(cfg, rep, A())
    res = {r.name.split(":")[0]: r.passed for r in rep.results}
    assert res == {"spectrum": True, "noise": True, "level": True}, [(r.name, r.detail) for r in rep.results]
    m = pd.read_parquet(man_dir / "cmu_arctic_l2chan.parquet")
    src = pd.read_parquet(man_dir / "cmu_arctic.parquet")
    assert len(m) == len(src) and m.utt_id.str.startswith("cmu_arctic_l2chan/").all()
    assert (m.sentence_id.values == src.sentence_id.values).all() and m.native.all()
    assert all(os.path.exists(p) for p in m.audio_path)
    # second run skips existing recordings
    rep2 = Report("9_build", cfg, title="t")
    s9.step_build(cfg, rep2, A())
    log = pd.read_csv(rep2.dir / "conversion_log.csv")
    assert log.skipped.all()


def _cfg(tmp_path, monkeypatch):
    from aes.config import load_config
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "run_name": "ctl", "model": "openai/whisper-base", "corpora": ["l2arctic", "cmu_arctic_l2chan"], "seed": 13,
        "utts_per_shard": 10,
        "paths": {"root": str(tmp_path), "manifests": str(tmp_path / "m"), "outputs": str(tmp_path / "out")},
        "control": {"base_run": "base", "source_corpus": "cmu_arctic", "target_corpus": "l2arctic"}}))
    for v in ("AES_ROOT", "AES_RAW", "AES_MANIFESTS", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    return load_config(cfg_path)


@pytest.mark.parametrize("matched,ci,expect", [(0.020, (0.012, 0.028), "survives"),
                                               (0.008, (0.002, 0.014), "shrinks"),
                                               (0.002, (-0.004, 0.008), "no longer")])
def test_compare_verdicts(tmp_path, monkeypatch, matched, ci, expect):
    from aes.runlog import Report
    cfg = _cfg(tmp_path, monkeypatch)
    rd = cfg.paths.reports / "stage_8"
    for run, est, lo, hi in (("base", 0.023, 0.017, 0.029), ("ctl", matched, *ci)):
        (rd / run).mkdir(parents=True)
        pd.DataFrame([{"id": "P1", "outcome": "error rate", "contrast": "C - N", "estimate": est, "ci_lo": lo,
                       "ci_hi": hi, "mean_N": 0.009},
                      {"id": "P1", "outcome": "error rate", "contrast": "D - C (check)", "estimate": 0.07,
                       "ci_lo": 0.04, "ci_hi": 0.1, "mean_N": np.nan}]).to_csv(rd / run / "decisive_tests.csv",
                                                                                 index=False)
    rep = Report("9", cfg, title="t")
    s9.step_compare(cfg, rep)
    verdict = dict(rep.sections)["Verdict"]
    assert expect in verdict, verdict


def test_check_needs_l2arctic_word_tables(tmp_path, monkeypatch):
    from aes.data.manifest import finalize
    from aes.decode.driver import words_shard_dir
    from aes.runlog import Report
    cfg = _cfg(tmp_path, monkeypatch)
    cfg.paths.manifests.mkdir(parents=True)
    for corpus in ("l2arctic", "cmu_arctic_l2chan"):
        rows = [{"utt_id": f"{corpus}/A/u{k:02d}", "speaker_id": "A", "audio_path": "x.wav", "ref_text": "a b",
                 "sentence_id": f"s{k}", "split": "development", "native": corpus != "l2arctic"} for k in range(25)]
        finalize(pd.DataFrame(rows), corpus).to_parquet(cfg.paths.manifests / f"{corpus}.parquet", index=False)
    rep = Report("9_check", cfg, title="t")
    s9.step_check(cfg, rep)
    assert rep.results[-1].passed is False and "0 of 3" in rep.results[-1].detail
    for i in range(3):
        words_shard_dir(cfg, "l2arctic", i).mkdir(parents=True)
    rep = Report("9_check", cfg, title="t")
    s9.step_check(cfg, rep)
    assert rep.results[-1].passed is True
