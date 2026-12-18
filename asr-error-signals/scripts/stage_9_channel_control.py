#!/usr/bin/env python
"""Stage 9 (exploratory): recording-matching control for the accent penalty (Stage 8, P1).

Why: every native speaker comes from CMU ARCTIC and every non-native speaker from L2-ARCTIC. The
two corpora were recorded with different microphones, rooms and levels, so part of the Stage 8
accent penalty could come from the recording setup and not from the accent. This stage makes a
copy of the CMU ARCTIC recordings that sounds like L2-ARCTIC's recording setup, decodes only that
copy, and reruns Stage 8 with it as the native side. If the penalty is mainly a recording
effect, it should shrink a lot or vanish.

What "sounds like L2-ARCTIC" means here (all measured from the audio, at 16 kHz):
  1. spectrum   the long-term spectrum of speech frames (microphone and room colouring) is
                matched with a smooth equalising filter (gain limited to +-15 dB);
  2. noise      L2-ARCTIC-shaped stationary noise is added, so each copy reaches a signal-to-noise
                ratio drawn from L2-ARCTIC's own distribution (same blind estimator as Stage 1);
  3. level      the speech level is set to L2-ARCTIC's median speech level.
Not matched: reverberation and any non-stationary background sounds. The report says so.

Steps (--step):
  check    the model's L2-ARCTIC word tables must already exist; otherwise decoding the control
           config would decode L2-ARCTIC again without hidden states. Exit 1 if any is missing.
  build    write the matched copy (once; shared by all models) and its manifest. CPU only.
  compare  after Stage 1 decode and Stage 8 have run on the control config: original vs matched
           penalty, side by side, with a plain verdict. CPU only.

The control config names the corpora [l2arctic, <matched corpus>] and has a `control` block:
  control: {base_run: pilot_whisper_large_v3, source_corpus: cmu_arctic, target_corpus: l2arctic}

Usage:
  python scripts/stage_9_channel_control.py --config configs/control/l2chan_whisper_large_v3.yaml --step build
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
from scipy.signal import fftconvolve, firwin2

from aes.config import load_config
from aes.data.audio import SR, load_audio, snr_estimate
from aes.data.manifest import finalize, load_manifest
from aes.decode.driver import shard_plan, words_shard_dir
from aes.io import hash_unit, write_json, write_table
from aes.runlog import Report, seed_everything

N_FFT, HOP = 512, 160
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
BAND = (FREQS >= 100) & (FREQS <= 7000)     # where the spectra are compared
MAX_GAIN_DB = 15.0
SMOOTH_BINS = 9                              # about 280 Hz moving average


# ------------------------------------------------------------------ signal measurements
def frame_power(x: np.ndarray) -> np.ndarray:
    """Power spectrum per frame (frames x bins), Hann window."""
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 2


def measure(x: np.ndarray) -> dict:
    """Speech spectrum shape, noise spectrum shape, SNR estimate and speech level of one recording.
    Speech frames: the loudest half. Noise frames: the quietest 10%."""
    P = frame_power(x)
    e = P.sum(1)
    sp, nz = P[e >= np.percentile(e, 50)], P[e <= np.percentile(e, 10)]
    s = sp.mean(0)
    nn = nz.mean(0)
    # speech level in dBFS from the time signal over the same loud frames
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, max(0, N_FFT - len(x)))), N_FFT)[::HOP]
    fe = (fr ** 2).mean(1)
    lvl = 10 * np.log10(fe[fe >= np.percentile(fe, 50)].mean() + 1e-12)
    return {"speech": s / s.sum(), "noise": nn / nn.sum(), "snr": snr_estimate(x), "level": lvl}


def ltas_db(shapes: list[np.ndarray]) -> np.ndarray:
    return 10 * np.log10(np.mean(shapes, axis=0) + 1e-20)


def smooth(v: np.ndarray, k: int = SMOOTH_BINS) -> np.ndarray:
    pad = np.pad(v, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def eq_filter(src_db: np.ndarray, tgt_db: np.ndarray, numtaps: int = 511) -> tuple[np.ndarray, np.ndarray]:
    """Linear-phase FIR that moves the source long-term spectrum toward the target one. The overall
    gain is removed (level is set separately) and the gain is limited to +-MAX_GAIN_DB."""
    g = smooth(tgt_db - src_db)
    g = g - np.median(g[BAND])
    g = np.clip(g, -MAX_GAIN_DB, MAX_GAIN_DB)
    g[~BAND] = np.clip(g[~BAND], -MAX_GAIN_DB, 0)          # never boost outside the compared band
    h = firwin2(numtaps, FREQS / (SR / 2), 10 ** (g / 20))
    return h, g


def noise_filter(noise_db: np.ndarray, numtaps: int = 511) -> np.ndarray:
    g = smooth(noise_db)
    g = g - g.max()
    return firwin2(numtaps, FREQS / (SR / 2), 10 ** (np.clip(g, -60, 0) / 20))


def add_noise_to_snr(x: np.ndarray, noise: np.ndarray, target: float, iters: int = 30) -> tuple[np.ndarray, float]:
    """Scale `noise` so that snr_estimate(x + g*noise) is close to `target` (bisection on log g).
    If x is already at or below the target, it is returned unchanged (g = 0)."""
    if not np.isfinite(target) or snr_estimate(x) <= target:
        return x, 0.0
    lo, hi = -8.0, 2.0          # log10 of the gain relative to the speech RMS
    rms_x, rms_n = np.sqrt((x ** 2).mean()) + 1e-12, np.sqrt((noise ** 2).mean()) + 1e-12
    unit = noise * (rms_x / rms_n)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if snr_estimate(x + 10 ** mid * unit) > target:
            lo = mid
        else:
            hi = mid
    g = 10 ** ((lo + hi) / 2)
    return x + g * unit, g


def set_level(x: np.ndarray, target_db: float) -> tuple[np.ndarray, bool]:
    y = x * 10 ** ((target_db - measure(x)["level"]) / 20)
    peak = np.abs(y).max()
    if peak > 0.99:
        return y * (0.99 / peak), True
    return y, False


# ------------------------------------------------------------------ build
def sample_utts(man: pd.DataFrame, n: int, seed: int, tag: str) -> pd.DataFrame:
    """About n utterances spread evenly over speakers (seeded hash, reproducible)."""
    man = man.copy()
    man["_h"] = [hash_unit(tag, seed, u) for u in man.utt_id]
    per = max(1, n // man.speaker_id.nunique())
    return man.sort_values("_h").groupby("speaker_id").head(per)


def _measure_row(args):
    path, s, e = args
    return measure(load_audio(path, s, e))


def measure_many(df: pd.DataFrame, workers: int) -> list[dict]:
    jobs = list(zip(df.audio_path, df.start_s, df.end_s))
    with Pool(workers) as p:
        return p.map(_measure_row, jobs, chunksize=8)


_G: dict = {}


def _init(g):
    _G.update(g)


def _convert(args):
    uid, path, s, e, out = args
    if os.path.exists(out) and not _G["rebuild"]:
        return {"utt_id": uid, "skipped": True}
    x = load_audio(path, s, e)
    snr_before = snr_estimate(x)
    y = fftconvolve(x, _G["h_eq"], mode="same").astype(np.float64)
    rng = np.random.default_rng(int(hash_unit("l2chan-noise", _G["seed"], uid) * 2**31))
    n = fftconvolve(rng.standard_normal(len(y) + 1024), _G["h_noise"], mode="same")[512:512 + len(y)]
    snrs = _G["snr_pool"]
    target = float(snrs[int(hash_unit("l2chan-snr", _G["seed"], uid) * len(snrs)) % len(snrs)])
    y, gain = add_noise_to_snr(y, n, target)
    y, clipped = set_level(y, _G["level"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = out + ".tmp.wav"
    sf.write(tmp, y.astype(np.float32), SR, subtype="FLOAT")
    os.replace(tmp, out)
    return {"utt_id": uid, "skipped": False, "snr_before": snr_before, "snr_target": target,
            "snr_after": snr_estimate(y), "noise_added": gain > 0, "clipped": clipped}


def step_build(cfg, rep, args) -> None:
    ctl = cfg.control
    src_name, tgt_name = ctl["source_corpus"], ctl["target_corpus"]
    name = [c for c in cfg.corpora if c != tgt_name][0]
    workers = max(1, int(os.environ.get("AES_WORKERS", os.cpu_count() or 2)))
    src, tgt = load_manifest(cfg.paths, src_name), load_manifest(cfg.paths, tgt_name)
    n_ref = int(ctl.get("n_reference_utts", 480))
    rep.add("Setup", f"Source (native) corpus `{src_name}`, {len(src)} utterances; recording target `{tgt_name}`. "
                     f"Matched copy `{name}`. Reference statistics from about {n_ref} utterances per corpus, "
                     f"spread evenly over speakers. Workers: {workers}.")

    ts, ss = sample_utts(tgt, n_ref, cfg.seed, "l2chan-ref"), sample_utts(src, n_ref, cfg.seed, "l2chan-ref")
    mt, ms = measure_many(ts, workers), measure_many(ss, workers)
    tgt_speech, src_speech = ltas_db([m["speech"] for m in mt]), ltas_db([m["speech"] for m in ms])
    tgt_noise = ltas_db([m["noise"] for m in mt])
    h_eq, gain_db = eq_filter(src_speech, tgt_speech)
    h_noise = noise_filter(tgt_noise)
    snr_pool = np.array(sorted(m["snr"] for m in mt if np.isfinite(m["snr"])))
    level = float(np.median([m["level"] for m in mt]))
    ref = {"freqs": FREQS.tolist(), "eq_gain_db": gain_db.tolist(), "target_speech_ltas_db": tgt_speech.tolist(),
           "source_speech_ltas_db": src_speech.tolist(), "target_noise_ltas_db": tgt_noise.tolist(),
           "target_snr_pool": snr_pool.tolist(), "target_speech_level_dbfs": level,
           "source_snr_median": float(np.median([m["snr"] for m in ms])),
           "source_speech_level_dbfs": float(np.median([m["level"] for m in ms]))}
    write_json(ref, rep.dir / "channel_reference.json")

    out_root = cfg.paths.outputs / "derived_audio" / name
    jobs = []
    for r in src.itertuples():
        rel = r.utt_id.split("/", 1)[1] if "/" in r.utt_id else r.utt_id
        jobs.append((r.utt_id, r.audio_path, r.start_s, r.end_s, str(out_root / f"{rel}.wav")))
    g = {"h_eq": h_eq, "h_noise": h_noise, "snr_pool": snr_pool, "level": level, "seed": cfg.seed,
         "rebuild": args.rebuild}
    with Pool(workers, initializer=_init, initargs=(g,)) as p:
        log = pd.DataFrame(p.map(_convert, jobs, chunksize=16))
    write_table(log, rep.dir / "conversion_log")
    done = log[~log.skipped]

    man = src.copy()
    man["utt_id"] = [f"{name}/{j[0].split('/', 1)[1] if '/' in j[0] else j[0]}" for j in jobs]
    man["audio_path"] = [j[4] for j in jobs]
    man["start_s"], man["end_s"] = np.nan, np.nan
    man = finalize(man, name)
    out = cfg.paths.manifests / f"{name}.parquet"
    man.to_parquet(out, index=False)
    rep.add("Output", f"{len(man)} recordings in `{out_root}`; manifest `{out}`. "
                      f"{len(done)} written now, {int(log.skipped.sum())} already present (use --rebuild to redo).")

    # ---- acceptance: does the copy now measure like the target, and closer than the original?
    ds = sample_utts(man, n_ref, cfg.seed, "l2chan-ref")
    md = measure_many(ds, workers)
    der_speech = ltas_db([m["speech"] for m in md])

    def dist(a, b):
        d = (a - b)[BAND]
        return float(np.sqrt(np.mean((d - d.mean()) ** 2)))
    before, after = dist(src_speech, tgt_speech), dist(der_speech, tgt_speech)
    snr_t, snr_s, snr_d = (float(np.median([m["snr"] for m in x])) for x in (mt, ms, md))
    lv_t, lv_s, lv_d = (float(np.median([m["level"] for m in x])) for x in (mt, ms, md))
    rows = [{"measure": "speech spectrum distance to target (dB, RMS over 100-7000 Hz)", "target": 0.0,
             "original": before, "matched": after},
            {"measure": "median SNR estimate (dB)", "target": snr_t, "original": snr_s, "matched": snr_d},
            {"measure": "median speech level (dBFS)", "target": lv_t, "original": lv_s, "matched": lv_d}]
    T = pd.DataFrame(rows)
    write_table(T, rep.dir / "channel_match")
    rep.add_table("How closely the matched copy measures like the target corpus", T.round(2))
    rep.check("spectrum: matched copy is closer to the target than the original, and within 3 dB",
              after < before and after < 3.0, f"{before:.2f} dB -> {after:.2f} dB")
    rep.check("noise: median SNR within 2 dB of the target", abs(snr_d - snr_t) < 2.0,
              f"target {snr_t:.1f}, original {snr_s:.1f}, matched {snr_d:.1f}")
    rep.check("level: median speech level within 1 dB of the target", abs(lv_d - lv_t) < 1.0,
              f"target {lv_t:.1f}, original {lv_s:.1f}, matched {lv_d:.1f}")
    if len(done):
        rep.add("Conversion", f"Noise added to {done.noise_added.mean():.1%} of recordings (the rest were already "
                              f"noisier than their drawn target). Peak-limited to avoid clipping: "
                              f"{done.clipped.mean():.1%}.")
    rep.add("Not matched", "Reverberation and non-stationary background sounds are not matched. The equaliser "
                           "corrects the average spectrum over all speakers, so it also removes part of any "
                           "average spectral difference between native and non-native voices; that makes the "
                           "control conservative (it can only remove penalty, not add it).")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for v, lab in ((tgt_speech, f"{tgt_name} (target)"), (src_speech, f"{src_name} (original)"),
                       (der_speech, f"{name} (matched)")):
            ax.plot(FREQS[1:], v[1:] - np.median(v[BAND]), label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("speech spectrum (dB, median 0)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(rep.dir / "spectra.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        rep.add("Figure", f"not drawn: {e}")


# ------------------------------------------------------------------ check and compare
def step_check(cfg, rep) -> None:
    tgt = cfg.control["target_corpus"]
    plan = [(c, i) for c, i, _ in shard_plan(cfg) if c == tgt]
    missing = [i for c, i in plan if not words_shard_dir(cfg, c, i).exists()]
    rep.check(f"{tgt} word tables exist for {cfg.model_tag}", not missing and len(plan) > 0,
              f"{len(plan) - len(missing)} of {len(plan)} shards present"
              + ("" if not missing else f"; missing {missing}. Run the pilot config's Stage 1 first."))


def step_compare(cfg, rep) -> None:
    base, ctl_run = cfg.control["base_run"], cfg.run_name
    rd = cfg.paths.reports / "stage_8"
    fa, fb = rd / base / "decisive_tests.csv", rd / ctl_run / "decisive_tests.csv"
    if not (fa.exists() and fb.exists()):
        rep.check("Stage 8 results for both runs", False, f"need {fa} and {fb}")
        return
    A, B = pd.read_csv(fa), pd.read_csv(fb)
    rows = []
    for tag in ["P1", "P2", "P3", "S1", "S2"]:
        a = A[(A.id == tag) & (A.contrast == "C - N")]
        b = B[(B.id == tag) & (B.contrast == "C - N")]
        if a.empty or b.empty or pd.isna(a.estimate.iloc[0]) or pd.isna(b.estimate.iloc[0]):
            continue
        a, b = a.iloc[0], b.iloc[0]
        rows.append({"id": tag, "outcome": a.outcome, "native_mean_original": a.mean_N, "native_mean_matched": b.mean_N,
                     "penalty_original": a.estimate, "ci_original": f"[{a.ci_lo:.4f}, {a.ci_hi:.4f}]",
                     "penalty_matched": b.estimate, "ci_matched": f"[{b.ci_lo:.4f}, {b.ci_hi:.4f}]",
                     "share_remaining": b.estimate / a.estimate if a.estimate else np.nan})
    T = pd.DataFrame(rows)
    write_table(T, rep.dir / "original_vs_matched")
    rep.add_table("Accent penalty with the original native recordings and with the recording-matched copy",
                  T.round(4), note="penalty = correctly pronounced non-native words minus native words at the same "
                                   "sentence positions (Stage 8). share_remaining = matched / original.")
    each = rd / ctl_run / "each_native_speaker.csv"
    if each.exists():
        E = pd.read_csv(each)
        rep.add_table("Matched copy: penalty against each native speaker alone", E.round(4))
    p1 = T[T.id == "P1"]
    if p1.empty:
        rep.add("Verdict", "P1 missing; no verdict.")
        return
    r = p1.iloc[0]
    lo = float(r.ci_matched.strip("[]").split(",")[0])
    share = r.share_remaining
    if lo > 0 and share >= 0.5:
        v = (f"The accent penalty survives recording matching: {share:.0%} of it remains and the interval "
             f"excludes zero. The recording setup does not explain it.")
    elif lo > 0:
        v = (f"The penalty shrinks to {share:.0%} of its original size but stays above zero. Part of it was a "
             f"recording effect; report the matched estimate as the main number.")
    else:
        v = ("After recording matching the penalty is no longer distinguishable from zero. The Stage 8 penalty "
             "cannot be attributed to accent with this data.")
    rep.add("Verdict", v)
    write_json({"verdict": v, "table": T.to_dict("records")}, rep.dir / "summary.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["check", "build", "compare"])
    ap.add_argument("--rebuild", action="store_true", help="build: rewrite recordings that already exist")
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if "control" not in cfg:
        print("this config has no `control` block; use a configs/control/*.yaml file", file=sys.stderr)
        return 1
    seed_everything(cfg.seed)
    stage = {"build": "9_build", "check": "9_check", "compare": "9"}[args.step]
    title = {"build": "Recording-matched copy of the native corpus", "check": "Control run pre-check",
             "compare": "Recording-matching control for the accent penalty"}[args.step]
    rep = Report(stage, cfg, title=title)
    rep.add("Status", "**Exploratory.** A control for Stage 8 (see the script's docstring).")
    {"build": lambda: step_build(cfg, rep, args), "check": lambda: step_check(cfg, rep),
     "compare": lambda: step_compare(cfg, rep)}[args.step]()
    rc = rep.finish()
    return 1 if args.step == "check" and rc != 0 else rc


if __name__ == "__main__":
    sys.exit(main())
