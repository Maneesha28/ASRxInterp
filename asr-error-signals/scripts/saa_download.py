#!/usr/bin/env python
"""Download the Speech Accent Archive (George Mason University) from its public OSF repositories.

  transcriptions  osf.io/yh23d  folder transcription_texts  (~1,266 plain-text IPA files, UTF-8)
  speaker sheet   osf.io/yh23d  speaker_information.xlsx
  audio           osf.io/e2j5y  folder flac_files            (lossless; only files with a transcription,
                                                             unless --all-audio)
Licence: CC BY-NC-SA 4.0 (non-commercial research use; cite Weinberger, 2015, Speech Accent Archive).

Writes  $AES_RAW/saa/txt/<name>.txt, $AES_RAW/saa/flac/<name>.flac, $AES_RAW/saa/speaker_information.xlsx
Run where there is internet (a CHPC login node). Files already present are skipped, so it can be rerun.

  python scripts/saa_download.py --out $AES_RAW/saa
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.osf.io/v2/nodes/{node}/files/osfstorage/{folder}"
TEXT_NODE, AUDIO_NODE = "yh23d", "e2j5y"
UA = {"User-Agent": "research-data-download/1.0"}


def get_json(url: str) -> dict:
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if k == 4:
                raise
            print(f"retry {url}: {e}", flush=True)
            time.sleep(2 + 3 * k)
    raise RuntimeError


def listing(node: str, folder: str = "") -> list[dict]:
    """All entries of an OSF folder (follows pagination)."""
    url = API.format(node=node, folder=(folder + "/") if folder else "") + "?page[size]=100"
    out = []
    while url:
        d = get_json(url)
        out += d["data"]
        url = d["links"].get("next")
    return out


def folder_id(node: str, name: str) -> str:
    for x in listing(node):
        if x["attributes"]["kind"] == "folder" and x["attributes"]["name"] == name:
            return x["id"]
    raise FileNotFoundError(f"folder {name} not found in osf.io/{node}")


def download(url: str, dest: Path, size: int | None) -> str:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "skip"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                tmp.write_bytes(r.read())
            if size is not None and tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            if k == 4:
                return f"FAILED {e}"
            time.sleep(2 + 3 * k)
    return "FAILED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="normally $AES_RAW/saa")
    ap.add_argument("--all-audio", action="store_true", help="also audio without a transcription")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "txt").mkdir(parents=True, exist_ok=True)
    (out / "flac").mkdir(parents=True, exist_ok=True)

    root = listing(TEXT_NODE)
    jobs = []
    for x in root:
        a = x["attributes"]
        if a["kind"] == "file" and a["name"].endswith(".xlsx"):
            jobs.append((x["links"]["download"], out / a["name"], a.get("size")))
    txt = listing(TEXT_NODE, folder_id(TEXT_NODE, "transcription_texts"))
    names = set()
    for x in txt:
        a = x["attributes"]
        if a["kind"] == "file" and a["name"].endswith(".txt"):
            names.add(a["name"][:-4])
            jobs.append((x["links"]["download"], out / "txt" / a["name"], a.get("size")))
    print(f"{len(names)} transcriptions listed", flush=True)
    fl = listing(AUDIO_NODE, folder_id(AUDIO_NODE, "flac_files"))
    n_audio = 0
    for x in fl:
        a = x["attributes"]
        stem = a["name"].rsplit(".", 1)[0]
        if a["kind"] == "file" and (args.all_audio or stem in names):
            jobs.append((x["links"]["download"], out / "flac" / a["name"], a.get("size")))
            n_audio += 1
    print(f"{len(fl)} audio files listed, {n_audio} to fetch", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda j: download(*j), jobs))
    bad = [(j[1].name, r) for j, r in zip(jobs, res) if r.startswith("FAILED")]
    print(f"done: {res.count('ok')} downloaded, {res.count('skip')} already present, {len(bad)} failed", flush=True)
    for n, r in bad[:20]:
        print(f"  {n}: {r}")
    missing = sorted(n for n in names if not (out / "flac" / f"{n}.flac").exists())
    if missing:
        print(f"{len(missing)} transcribed speakers have no FLAC file (e.g. {missing[:5]})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
