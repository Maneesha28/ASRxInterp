#!/usr/bin/env python
"""Download the Speech Accent Archive (George Mason University) from its public OSF repositories.

  transcriptions  osf.io/yh23d  folder transcription_texts  (~1,266 plain-text IPA files, UTF-8)
  speaker sheet   osf.io/yh23d  speaker_information.xlsx
  audio           osf.io/e2j5y  folder flac_files            (lossless; files with a transcription, plus native
                                                             English readings without one; --all-audio: all)
Licence: CC BY-NC-SA 4.0 (non-commercial research use; cite Weinberger, 2015, Speech Accent Archive).

Writes  $AES_RAW/saa/txt/<name>.txt, $AES_RAW/saa/flac/<name>.flac, $AES_RAW/saa/speaker_information.xlsx
Run where there is internet (a CHPC login node). Files already present are skipped, so it can be rerun.
OSF rate-limits fast clients (HTTP 429); downloads are spaced out and pause when that happens.

  python scripts/saa_download.py --out $AES_RAW/saa
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WB = "https://files.osf.io/v1/resources/{node}/providers/osfstorage{path}"
TEXT_NODE, AUDIO_NODE = "yh23d", "e2j5y"
UA = {"User-Agent": "research-data-download/1.0"}


def get_json(url: str) -> dict:
    for k in range(8):
        THROTTLE.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            if k == 7:
                raise
            print(f"retry {url}: {e}", flush=True)
            if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                THROTTLE.pause(min(30 * 2 ** k, 600))
            else:
                time.sleep(2 + 3 * k)
    raise RuntimeError


def listing(node: str, folder: str = "/") -> list[dict]:
    """All entries of an OSF folder, from OSF's file server (WaterButler): one request per folder.
    The paged v2 API (api.osf.io) was down or stalled on later pages; the file server was not."""
    return get_json(WB.format(node=node, path=folder))["data"]


def folder_id(node: str, name: str) -> str:
    for x in listing(node):
        if x["attributes"]["kind"] == "folder" and x["attributes"]["name"] == name:
            return x["attributes"]["path"]
    raise FileNotFoundError(f"folder {name} not found in osf.io/{node}")


class Throttle:
    """Shared by all threads. OSF answers HTTP 429 (too many requests) when it is hit too fast. Each request
    waits for its turn (at least `gap` seconds apart), and a 429 pauses every thread, honouring Retry-After."""

    def __init__(self, gap: float):
        self.gap, self.lock, self.next_t = gap, threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            t = max(time.monotonic(), self.next_t)
            self.next_t = t + self.gap
        time.sleep(max(0.0, t - time.monotonic()))

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.next_t = max(self.next_t, time.monotonic() + seconds)


THROTTLE = Throttle(0.5)


def download(url: str, dest: Path, size: int | None, tries: int = 10) -> str:
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "skip"
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        THROTTLE.wait()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                tmp.write_bytes(r.read())
            if size is not None and tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if k == tries - 1:
                return f"FAILED {e}"
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                wait = float(ra) if ra and ra.isdigit() else min(30 * 2 ** k, 600)
                print(f"rate limited by OSF; all downloads pause {wait:.0f} s", flush=True)
                THROTTLE.pause(wait)
            else:
                time.sleep(2 + 3 * k)
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                return f"FAILED {e}"
            time.sleep(2 + 3 * k)
    return "FAILED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="normally $AES_RAW/saa")
    ap.add_argument("--all-audio", action="store_true", help="also non-native audio without a transcription")
    ap.add_argument("--no-extra-natives", action="store_true",
                    help="skip native English audio that has no transcription (robustness check data)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--gap", type=float, default=0.5,
                    help="seconds between requests, over all workers (OSF rate-limits fast clients)")
    args = ap.parse_args()
    THROTTLE.gap = args.gap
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
        extra_native = not args.no_extra_natives and re.fullmatch(r"english\d+", stem) is not None
        if a["kind"] == "file" and (args.all_audio or stem in names or extra_native):
            jobs.append((x["links"]["download"], out / "flac" / a["name"], a.get("size")))
            n_audio += 1
    print(f"{len(fl)} audio files listed, {n_audio} to fetch", flush=True)
    todo = sum(not (d.exists() and (z is None or d.stat().st_size == z)) for _, d, z in jobs)
    print(f"{todo} files still missing; about {todo * args.gap / 60:.0f} min at one request per {args.gap} s", flush=True)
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
