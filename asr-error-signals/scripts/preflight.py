#!/usr/bin/env python
"""Pre-run check: finds the problems that crashed the 5 December run before any GPU time is spent.

It checks three things and exits 1 if any of them fails:
  1. models:  every model the run needs is in the Hugging Face cache WITH its weights file
              (a cached config without weights passed the old check and crashed later)
  2. data:    every audio file and every annotation file listed in the existing manifests still
              exists on disk (files had disappeared from scratch between two runs)
  3. CPUs:    how many CPUs this shell may use; prints a warning if the data loaders ask for more

Usage:
  python scripts/preflight.py --models openai/whisper-small facebook/wav2vec2-large-960h
  python scripts/preflight.py --models ... --skip-data        # e.g. before any manifest exists
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json",
                "pytorch_model.bin", "pytorch_model.bin.index.json")


def check_models(models: list[str]) -> list[str]:
    from huggingface_hub import snapshot_download

    errors = []
    print(f"== Models (HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE', '?')})")
    for m in models:
        try:
            snap = Path(snapshot_download(m, local_files_only=True))
        except Exception as e:  # noqa: BLE001
            errors.append(f"model {m}: not in the cache ({type(e).__name__})")
            print(f"  MISSING  {m}")
            continue
        weights = [f for f in WEIGHT_FILES if (snap / f).exists()]
        # a sharded checkpoint: every shard named in the index must exist
        shards_ok = True
        for idx in [w for w in weights if w.endswith(".index.json")]:
            import json
            names = set(json.loads((snap / idx).read_text()).get("weight_map", {}).values())
            missing = [n for n in names if not (snap / n).exists()]
            if missing:
                shards_ok = False
                errors.append(f"model {m}: {len(missing)} weight shards missing, e.g. {missing[0]}")
        if not weights:
            errors.append(f"model {m}: cached, but no weights file ({', '.join(WEIGHT_FILES[::2])})")
            print(f"  NO WEIGHTS  {m}  ({snap})")
        elif shards_ok:
            size = sum((snap / w).stat().st_size for w in weights) / 1e9
            print(f"  ok  {m}  ({weights[0]}, {size:.1f} GB)")
    return errors


def check_data(manifests: Path) -> list[str]:
    import pandas as pd

    errors = []
    print(f"== Data files listed in the manifests ({manifests})")
    files = sorted(manifests.glob("*.parquet"))
    if not files:
        print("  no manifests yet; Stage 0 will build them (run chpc/2_check_data.sh to check the raw data)")
        return errors
    for f in files:
        m = pd.read_parquet(f)
        audio = m["audio_path"].drop_duplicates()
        gone = [p for p in audio if not os.path.exists(p)]
        line = f"  {f.stem}: {len(audio)} audio files, {len(gone)} missing"
        if "has_phone_annotation" in m and m["has_phone_annotation"].fillna(False).any():
            ann = [str(Path(p).parent.parent / "annotation" / (Path(p).stem + ".TextGrid"))
                   for p in m.loc[m["has_phone_annotation"].fillna(False).astype(bool), "audio_path"]]
            ann_gone = [p for p in ann if not os.path.exists(p)]
            line += f"; {len(ann)} annotation files, {len(ann_gone)} missing"
        else:
            ann_gone = []
        print(line)
        if gone or ann_gone:
            lost = pd.Series([Path(p).parent.parent.name for p in gone + ann_gone]).value_counts()
            print("    missing files by speaker folder: " + ", ".join(f"{k}={v}" for k, v in lost.items()))
            for p in (gone + ann_gone)[:5]:
                print(f"    e.g. {p}")
            errors.append(f"{f.stem}: {len(gone)} audio and {len(ann_gone)} annotation files listed in the "
                          f"manifest are missing on disk. Restore them from the original download.")
    return errors


def check_cpus(workers: int) -> list[str]:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    print(f"== CPUs: this shell may use {n}; data loaders ask for {workers} workers")
    if n < 4:
        print("  WARNING: very few CPUs. Get the node with chpc/0_request_gpu_node.sh (it now uses srun,\n"
              "  which passes the CPU request to the shell). The runner lowers the worker count to fit.")
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--manifests", default=os.environ.get("AES_MANIFESTS", "data/manifests"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("AES_WORKERS", "0") or 0))
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()
    errors = check_models(args.models)
    if not args.skip_data:
        errors += check_data(Path(args.manifests))
    errors += check_cpus(args.workers)
    print()
    if errors:
        print("PREFLIGHT FAILED. Nothing was run. Fix these first:")
        for e in errors:
            print(f"  - {e}")
        if any(e.startswith("model") for e in errors):
            print("  To download a model (needs internet; a login node works):\n"
                  "    source chpc/settings.sh && aes_activate\n"
                  "    HF_HUB_OFFLINE=0 python -c \"from huggingface_hub import snapshot_download as s; "
                  "s('<model id>')\"")
        return 1
    print("PREFLIGHT OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
