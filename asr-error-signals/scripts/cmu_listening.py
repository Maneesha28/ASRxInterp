#!/usr/bin/env python
"""Listening check for the extra CMU ARCTIC speakers: which of them are native speakers of English?

The festvox documentation that describes the speakers was unreachable, so nativeness is judged by
ear. This writes three short clips per extra speaker, and a label file to fill in:

  $AES_OUTPUTS/listening/<spk>_1.wav ... <spk>_3.wav
  $AES_RAW/cmu_arctic/speaker_labels.csv   speaker,native,accent,note   (native: yes / no / unsure)

Only speakers marked native=yes join the native group (corpus cmu_arctic_ext). Labels already in the
file are kept. Known from the Lhotse recipe: awb Scottish, jmk Canadian, ksp Indian.

  python scripts/cmu_listening.py --raw $AES_RAW/cmu_arctic --out $AES_OUTPUTS/listening
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_hf_cmu_arctic import ALL_SPEAKERS, SPEAKERS  # noqa: E402

HINTS = {"awb": "Scottish (Lhotse)", "jmk": "Canadian (Lhotse)", "ksp": "Indian (Lhotse)"}
CLIPS = ["arctic_a0001", "arctic_a0010", "arctic_a0100"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = raw / "speaker_labels.csv"
    old = {}
    if lab.exists():
        old = {r["speaker"]: r for r in csv.DictReader(lab.open())}
    rows = []
    for spk in [s for s in ALL_SPEAKERS if s not in SPEAKERS]:
        wav = raw / f"cmu_us_{spk}_arctic" / "wav"
        if not wav.is_dir():
            print(f"{spk}: not converted yet, skipping")
            continue
        avail = sorted(wav.glob("*.wav"))
        pick = [wav / f"{c}.wav" for c in CLIPS if (wav / f"{c}.wav").exists()] or avail[:3]
        for k, p in enumerate(pick[:3], 1):
            shutil.copyfile(p, out / f"{spk}_{k}.wav")
        rows.append(old.get(spk) or {"speaker": spk, "native": "", "accent": HINTS.get(spk, ""), "note": ""})
    with lab.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speaker", "native", "accent", "note"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} speakers; clips in {out}; fill in the 'native' column (yes/no/unsure) of {lab}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
