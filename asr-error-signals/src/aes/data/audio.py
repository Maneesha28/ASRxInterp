"""Audio loading: 16 kHz mono float32, optional segment cut, and a blind SNR estimate."""
from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000


def load_audio(path: str, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
    info = sf.info(path)
    sr = info.samplerate
    start = int(round(start_s * sr)) if start_s is not None and not np.isnan(start_s) else 0
    stop = int(round(end_s * sr)) if end_s is not None and not np.isnan(end_s) else None
    x, sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def snr_estimate(x: np.ndarray, sr: int = SR, frame_s: float = 0.025) -> float:
    """Percentile-energy SNR estimate in dB.

    Frame energies over 25 ms frames; 'noise' is the 10th percentile and 'signal' the
    90th percentile. A crude blind estimate used only as a B-ac covariate; the plan does
    not name an estimator, so this choice is recorded in the Stage 1 report.
    """
    n = int(sr * frame_s)
    if len(x) < 2 * n:
        return float("nan")
    m = len(x) // n
    e = (x[: m * n].reshape(m, n) ** 2).mean(axis=1) + 1e-10
    lo, hi = np.percentile(e, 10), np.percentile(e, 90)
    return float(10 * np.log10(hi / lo))
