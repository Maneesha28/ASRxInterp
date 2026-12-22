#!/usr/bin/env python
"""Transcribe manifest utterances with Microsoft VibeVoice-ASR (a speech recognizer built on a large
language model: a different architecture from Whisper and wav2vec2). Behavioural results only.

Runs in its own environment ($AES_SCRATCH/envs/vibevoice, made by chpc/8_get_new_data.sh) because it
needs transformers >= 5.3, while the main pipeline is pinned to 4.57. It imports nothing from the
aes package. Output, one file per corpus (resumable: finished chunks are skipped):

  $AES_OUTPUTS/hyps/VibeVoice-ASR-HF/<corpus>/chunk_<k>.parquet   utt_id, hyp_text

scripts/hyps_to_words.py (main environment) turns these into the usual Stage 1 word tables.
The model card's documented interface is used: apply_transcription_request(audio=<paths>) and
decode(..., return_format="transcription_only"), which removes speaker labels and timestamps.
Each utterance is written to a 16 kHz WAV first, because the documented input is a file path.

  python scripts/decode_vibevoice.py --manifests $AES_MANIFESTS --outputs $AES_OUTPUTS \
      --corpora l2arctic cmu_arctic cmu_arctic_ext saa splice --annotated-only
Model: microsoft/VibeVoice-ASR-HF (MIT licence, ~17 GB, cached in $HF_HUB_CACHE on scratch).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

MODEL = "microsoft/VibeVoice-ASR-HF"
TAG = MODEL.split("/")[-1]


def load16k(path: str, start, end) -> np.ndarray:
    info = sf.info(path)
    sr = info.samplerate
    a = int(round(start * sr)) if start is not None and not np.isnan(start) else 0
    b = int(round(end * sr)) if end is not None and not np.isnan(end) else None
    x, sr = sf.read(path, start=a, stop=b, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        from math import gcd

        from scipy.signal import resample_poly
        g = gcd(16000, sr)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--corpora", nargs="+", required=True)
    ap.add_argument("--annotated-only", action="store_true",
                    help="l2arctic: only utterances with phone annotation (what Stage 8 uses)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()

    import torch
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
    processor = AutoProcessor.from_pretrained(MODEL)
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(MODEL, device_map="auto", dtype=torch.bfloat16)
    model.eval()
    print(f"[vv] {MODEL} on {model.device}, dtype {model.dtype}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="vv_", dir=os.environ.get("AES_SCRATCH") or None))

    for corpus in args.corpora:
        mf = Path(args.manifests) / f"{corpus}.parquet"
        if not mf.exists():
            print(f"[vv] {corpus}: no manifest, skipping", flush=True)
            continue
        m = pd.read_parquet(mf).sort_values("utt_id").reset_index(drop=True)
        if corpus == "l2arctic" and args.annotated_only:
            m = m[m.has_phone_annotation.fillna(False).astype(bool)].reset_index(drop=True)
        out = Path(args.outputs) / "hyps" / TAG / corpus
        out.mkdir(parents=True, exist_ok=True)
        for k, a in enumerate(range(0, len(m), args.chunk)):
            f = out / f"chunk_{k:04d}.parquet"
            if f.exists():
                continue
            part = m.iloc[a:a + args.chunk]
            hyps = []
            for b in range(0, len(part), args.batch_size):
                rows = part.iloc[b:b + args.batch_size]
                paths = []
                for r in rows.itertuples():
                    p = tmp / (r.utt_id.replace("/", "__") + ".wav")
                    sf.write(p, load16k(r.audio_path, r.start_s, r.end_s), 16000)
                    paths.append(str(p))
                with torch.no_grad():
                    inputs = processor.apply_transcription_request(audio=paths).to(model.device, model.dtype)
                    ids = model.generate(**inputs)
                text = processor.decode(ids[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")
                hyps += [str(t).strip() for t in text]
                for p in paths:
                    os.remove(p)
            pd.DataFrame({"utt_id": part.utt_id.to_numpy(), "hyp_text": hyps}).to_parquet(f, index=False)
            print(f"[vv] {corpus}: {min(a + args.chunk, len(m))}/{len(m)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
