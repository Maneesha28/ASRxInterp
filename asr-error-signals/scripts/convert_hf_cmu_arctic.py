#!/usr/bin/env python
"""Fetch CMU ARCTIC from the Hugging Face copy MikhailT/cmu-arctic and write the original festvox
layout the pipeline reads. Default: the four US speakers of the pilot (bdl, slt, clb, rms); --all
fetches all 18 speakers (the extra ones become corpus cmu_arctic_ext once you mark which are native):

  <out>/cmu_us_<spk>_arctic/wav/arctic_a0001.wav ...
  <out>/cmu_us_<spk>_arctic/etc/txt.done.data      ( arctic_a0001 "Author of the danger trail, ..." )

Each parquet row embeds the original WAV file (16 kHz mono) and its original name, so the WAVs
are written byte for byte. Run where there is internet (a CHPC login or compute node):

  python scripts/convert_hf_cmu_arctic.py --out $AES_RAW/cmu_arctic [--all]
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download

SPEAKERS = ["bdl", "slt", "clb", "rms"]
ALL_SPEAKERS = ["aew", "ahw", "aup", "awb", "axb", "bdl", "clb", "eey", "fem", "gka", "jmk", "ksp", "ljm", "lnh",
                "rms", "rxr", "slp", "slt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="target folder, normally $AES_RAW/cmu_arctic")
    ap.add_argument("--speakers", nargs="*", default=SPEAKERS)
    ap.add_argument("--all", action="store_true", help="all 18 speakers")
    ap.add_argument("--cache", default=None, help="download folder (default: Hugging Face cache)")
    args = ap.parse_args()
    out = Path(args.out)
    if args.all:
        args.speakers = ALL_SPEAKERS
    d = Path(snapshot_download("MikhailT/cmu-arctic", repo_type="dataset", local_dir=args.cache,
                               allow_patterns=[f"data/{s}-*.parquet" for s in args.speakers]))
    for spk in args.speakers:
        files = sorted(d.glob(f"data/{spk}-*.parquet"))
        if not files:
            print(f"{spk}: no parquet found", file=sys.stderr)
            return 1
        root = out / f"cmu_us_{spk}_arctic"
        if (root / "etc" / "txt.done.data").exists():
            print(f"{spk}: already converted ({root})")
            continue
        (root / "wav").mkdir(parents=True, exist_ok=True)
        (root / "etc").mkdir(parents=True, exist_ok=True)
        lines, n, dur = [], 0, 0.0
        for f in files:
            for r in pq.read_table(f).to_pylist():
                assert r["speaker"] == spk, (r["speaker"], spk)
                a = r["audio"]
                name = Path(a.get("path") or "").name or "arctic_" + r["file"].split("-", 1)[1]
                uid = Path(name).stem                      # arctic_a0001
                info = sf.info(io.BytesIO(a["bytes"]))
                assert info.format == "WAV" and info.samplerate == 16000 and info.channels == 1, (uid, info)
                (root / "wav" / f"{uid}.wav").write_bytes(a["bytes"])
                text = " ".join(str(r["text"]).split()).replace('"', "'")
                lines.append(f'( {uid} "{text}" )')
                n += 1
                dur += info.duration
        (root / "etc" / "txt.done.data").write_text("\n".join(sorted(lines)) + "\n")
        print(f"{spk}: {n} utterances, {dur / 3600:.2f} h -> {root}")
    print("done; source: huggingface.co/datasets/MikhailT/cmu-arctic (community copy of CMU ARCTIC)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
