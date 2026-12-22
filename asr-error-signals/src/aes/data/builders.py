"""Manifest builders, one per corpus. Raw corpora under data/raw/<corpus>/ are read-only.

Verified layouts (from the corpus documentation):
  l2arctic    <SPK>/wav/*.wav, <SPK>/transcript/*.txt, <SPK>/annotation/*.TextGrid
  cmu_arctic  cmu_us_<spk>_arctic/wav/*.wav, cmu_us_<spk>_arctic/etc/txt.done.data
Best-effort layouts (NOT verified against a delivered copy; check before scaling):
  coraal      <component>/*.wav with matching tab-separated *.txt transcripts
  edacc       edacc_v1.0/{dev,test}/{segments,text,wav.scp} kaldi-style files
Generic CSV adapter (sonos, cv_matched, fairspeech, or any of the above):
  data/raw/<corpus>/aes_manifest_input.csv with at least
  speaker_id, audio_path (relative to data/raw/<corpus>/), ref_text
  and optionally utt_id, start_s, end_s, split, native, first_language, dialect_region,
  gender, age_band, ethnicity, is_child, slot_spans, official_split.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from ..io import hash_unit
from .manifest import EXTERNAL, finalize

# L2-ARCTIC v5.0 speakers: id -> (first language, gender)
L2ARCTIC_SPEAKERS = {
    "ABA": ("Arabic", "M"), "SKA": ("Arabic", "F"), "YBAA": ("Arabic", "M"), "ZHAA": ("Arabic", "F"),
    "BWC": ("Mandarin", "M"), "LXC": ("Mandarin", "F"), "NCC": ("Mandarin", "F"), "TXHC": ("Mandarin", "M"),
    "ASI": ("Hindi", "M"), "RRBI": ("Hindi", "M"), "SVBI": ("Hindi", "F"), "TNI": ("Hindi", "F"),
    "HJK": ("Korean", "F"), "HKK": ("Korean", "M"), "YDCK": ("Korean", "F"), "YKWK": ("Korean", "M"),
    "EBVS": ("Spanish", "M"), "ERMS": ("Spanish", "M"), "MBMPS": ("Spanish", "F"), "NJS": ("Spanish", "F"),
    "HQTV": ("Vietnamese", "M"), "PNV": ("Vietnamese", "F"), "THV": ("Vietnamese", "F"), "TLV": ("Vietnamese", "M"),
}
CMU_SPEAKERS = {"bdl": "M", "slt": "F", "clb": "F", "rms": "M"}
CMU_SPLIT = {"bdl": "development", "clb": "development", "rms": "confirmation", "slt": "confirmation"}


def _duration(path: Path) -> float:
    i = sf.info(str(path))
    return i.frames / i.samplerate


def l2arctic_dev_speakers(seed: int) -> set[str]:
    """Per first language: one female and one male speaker to development (seeded hash)."""
    dev = set()
    by_l1: dict[str, dict[str, list[str]]] = {}
    for spk, (l1, g) in L2ARCTIC_SPEAKERS.items():
        by_l1.setdefault(l1, {}).setdefault(g, []).append(spk)
    for l1, gs in by_l1.items():
        for g, spks in gs.items():
            dev.add(min(spks, key=lambda s: hash_unit("l2arctic-split", seed, s)))
    return dev


def build_l2arctic(raw: Path, seed: int) -> pd.DataFrame:
    root = raw / "l2arctic"
    dev = l2arctic_dev_speakers(seed)
    rows = []
    found = {}
    for d in sorted(root.rglob("*")):
        if d.is_dir() and d.name in L2ARCTIC_SPEAKERS and (d / "wav").is_dir():
            found.setdefault(d.name, d)
    missing = sorted(set(L2ARCTIC_SPEAKERS) - set(found))
    if missing:
        print(f"[l2arctic] WARNING missing speakers: {missing}")
    for spk, d in sorted(found.items()):
        l1, g = L2ARCTIC_SPEAKERS[spk]
        ann_dir = d / "annotation"
        for wav in sorted((d / "wav").glob("*.wav")):
            txt = d / "transcript" / (wav.stem + ".txt")
            if not txt.exists():
                continue
            rows.append({
                "utt_id": f"l2arctic/{spk}/{wav.stem}", "speaker_id": spk,
                "audio_path": str(wav), "start_s": np.nan, "end_s": np.nan,
                "duration_s": _duration(wav), "ref_text": txt.read_text().strip(),
                "split": "development" if spk in dev else "confirmation",
                "native": False, "first_language": l1, "gender": g,
                "has_phone_annotation": (ann_dir / (wav.stem + ".TextGrid")).exists(),
                "annotation_path": str(ann_dir / (wav.stem + ".TextGrid")),
            })
    df = pd.DataFrame(rows)
    df = df.drop(columns=["annotation_path"]) if len(df) else df
    out = finalize(df, "l2arctic")
    return out


def l2arctic_annotation_path(audio_path: str) -> Path:
    p = Path(audio_path)
    return p.parent.parent / "annotation" / (p.stem + ".TextGrid")


_TXT_DONE = re.compile(r'^\(\s*(\S+)\s+"(.*)"\s*\)\s*$')


def build_cmu_arctic(raw: Path, seed: int) -> pd.DataFrame:
    root = raw / "cmu_arctic"
    rows = []
    for spk, g in CMU_SPEAKERS.items():
        cands = [p for p in root.rglob("txt.done.data") if f"_{spk}_" in str(p.parent.parent.name) or
                 p.parent.parent.name.endswith(spk)]
        if not cands:
            print(f"[cmu_arctic] WARNING speaker {spk} not found")
            continue
        etc = cands[0]
        wav_dir = etc.parent.parent / "wav"
        for line in etc.read_text().splitlines():
            m = _TXT_DONE.match(line.strip())
            if not m:
                continue
            uid, text = m.groups()
            wav = wav_dir / f"{uid}.wav"
            if not wav.exists():
                continue
            rows.append({
                "utt_id": f"cmu_arctic/{spk}/{uid}", "speaker_id": spk, "audio_path": str(wav),
                "start_s": np.nan, "end_s": np.nan, "duration_s": _duration(wav), "ref_text": text,
                "split": CMU_SPLIT[spk], "native": True, "first_language": "English",
                "dialect_region": "US", "gender": g,
            })
    return finalize(pd.DataFrame(rows), "cmu_arctic")


def cmu_ext_speakers(raw: Path) -> dict[str, str]:
    """Extra CMU ARCTIC speakers marked native=yes in $AES_RAW/cmu_arctic/speaker_labels.csv (written by
    scripts/cmu_listening.py, filled in by ear): speaker -> accent note."""
    import csv
    lab = raw / "cmu_arctic" / "speaker_labels.csv"
    if not lab.exists():
        raise FileNotFoundError(f"{lab} missing: run scripts/cmu_listening.py and mark which speakers are native")
    out = {r["speaker"].strip(): (r.get("accent") or "").strip() for r in csv.DictReader(lab.open())
           if (r.get("native") or "").strip().lower() in {"yes", "y", "1", "true"} and r["speaker"].strip() not in CMU_SPEAKERS}
    if not out:
        raise FileNotFoundError(f"no speaker marked native=yes in {lab}")
    return out


def build_cmu_arctic_ext(raw: Path, seed: int) -> pd.DataFrame:
    """Extra native CMU ARCTIC speakers (same prompts as L2-ARCTIC). Each speaker goes to one split by hash."""
    root = raw / "cmu_arctic"
    rows = []
    for spk, accent in cmu_ext_speakers(raw).items():
        etc = root / f"cmu_us_{spk}_arctic" / "etc" / "txt.done.data"
        if not etc.exists():
            print(f"[cmu_arctic_ext] WARNING speaker {spk} not converted")
            continue
        split = "development" if hash_unit("cmu-ext-split", seed, spk) < 0.5 else "confirmation"
        for line in etc.read_text().splitlines():
            m = _TXT_DONE.match(line.strip())
            if not m:
                continue
            uid, text = m.groups()
            wav = etc.parent.parent / "wav" / f"{uid}.wav"
            if wav.exists():
                rows.append({"utt_id": f"cmu_arctic_ext/{spk}/{uid}", "speaker_id": spk, "audio_path": str(wav),
                             "start_s": np.nan, "end_s": np.nan, "duration_s": _duration(wav), "ref_text": text,
                             "split": split, "native": True, "first_language": "English",
                             "dialect_region": accent or None})
    return finalize(pd.DataFrame(rows), "cmu_arctic_ext")


def _merge_segments(seg: pd.DataFrame, max_s: float = 28.0) -> pd.DataFrame:
    """Merge adjacent segments from the same speaker in the same recording up to max_s."""
    seg = seg.sort_values(["audio_path", "start_s"]).reset_index(drop=True)
    out, cur = [], None
    for r in seg.itertuples(index=False):
        r = r._asdict()
        if (cur is not None and r["audio_path"] == cur["audio_path"] and r["speaker_id"] == cur["speaker_id"]
                and r["end_s"] - cur["start_s"] <= max_s and r["start_s"] >= cur["end_s"] - 1e-3):
            cur["end_s"] = r["end_s"]
            cur["ref_text"] = (cur["ref_text"] + " " + r["ref_text"]).strip()
        else:
            if cur is not None:
                out.append(cur)
            cur = dict(r)
    if cur is not None:
        out.append(cur)
    df = pd.DataFrame(out)
    df["duration_s"] = df["end_s"] - df["start_s"]
    return df


def build_coraal(raw: Path, seed: int, cap_hours: float = 20.0, max_seg_s: float = 28.0) -> pd.DataFrame:
    """CORAAL: interviewee speech only, merged to <= 28 s, capped evenly across speakers. UNVERIFIED layout."""
    root = raw / "coraal"
    rows = []
    for txt in sorted(root.rglob("*.txt")):
        wav = txt.with_suffix(".wav")
        if not wav.exists():
            continue
        try:
            t = pd.read_csv(txt, sep="\t", dtype=str, quoting=3)
        except Exception:  # noqa: BLE001
            continue
        if not {"Spkr", "StTime", "EnTime", "Content"} <= set(t.columns):
            continue
        interviewee = wav.stem.rsplit("_", 1)[0] if wav.stem.count("_") > 4 else wav.stem
        for r in t.itertuples(index=False):
            spk = str(r.Spkr)
            if "_int_" in spk or not spk.startswith(interviewee[:3]):
                continue
            rows.append({"speaker_id": spk, "audio_path": str(wav), "start_s": float(r.StTime),
                         "end_s": float(r.EnTime), "ref_text": str(r.Content)})
    if not rows:
        raise FileNotFoundError(f"No CORAAL transcripts parsed under {root}")
    df = _merge_segments(pd.DataFrame(rows), max_seg_s)
    from ..align.normalize import normalize_word
    df = df[df["ref_text"].map(lambda t: any(normalize_word(w) for w in t.split()))]
    # even cap across speakers: round-robin by speaker in hashed order
    df["_h"] = [hash_unit("coraal-cap", seed, a, s) for a, s in zip(df["audio_path"], df["start_s"])]
    df = df.sort_values(["speaker_id", "_h"])
    df["_rank"] = df.groupby("speaker_id").cumcount()
    df = df.sort_values(["_rank", "_h"])
    df = df[df["duration_s"].cumsum() <= cap_hours * 3600]
    df["utt_id"] = [f"coraal/{Path(a).stem}/{s:09.3f}" for a, s in zip(df["audio_path"], df["start_s"])]
    df["split"] = "external"
    df["dialect_region"] = df["audio_path"].map(lambda p: Path(p).stem.split("_")[0])
    df["native"] = True
    return finalize(df.drop(columns=["_h", "_rank"]), "coraal")


def build_edacc(raw: Path, seed: int, max_seg_s: float = 28.0) -> pd.DataFrame:
    """EdAcc kaldi-style release. UNVERIFIED layout."""
    root = raw / "edacc"
    rows = []
    for part in ("dev", "test"):
        dirs = list(root.rglob(part))
        dirs = [d for d in dirs if (d / "segments").exists() and (d / "text").exists()]
        if not dirs:
            continue
        d = dirs[0]
        wavscp = dict(l.split(maxsplit=1) for l in (d / "wav.scp").read_text().splitlines() if l.strip())
        text = dict((l.split(maxsplit=1) + [""])[:2] for l in (d / "text").read_text().splitlines() if l.strip())
        u2s = dict(l.split() for l in (d / "utt2spk").read_text().splitlines() if l.strip()) \
            if (d / "utt2spk").exists() else {}
        for l in (d / "segments").read_text().splitlines():
            if not l.strip():
                continue
            uid, rec, st, en = l.split()[:4]
            wav = wavscp[rec].strip()
            wav = wav if Path(wav).is_absolute() else str((d.parent / wav).resolve())
            rows.append({"speaker_id": u2s.get(uid, uid.rsplit("-", 1)[0]), "audio_path": wav,
                         "start_s": float(st), "end_s": float(en), "ref_text": text.get(uid, "")})
    if not rows:
        raise FileNotFoundError(f"No EdAcc kaldi files parsed under {root}")
    df = _merge_segments(pd.DataFrame(rows), max_seg_s)
    df["utt_id"] = [f"edacc/{Path(a).stem}/{s:09.3f}" for a, s in zip(df["audio_path"], df["start_s"])]
    df["split"] = "external"
    bg = list(root.rglob("linguistic_background.csv"))
    if bg:
        b = pd.read_csv(bg[0])
        key = next((c for c in b.columns if "participant" in c.lower() or "speaker" in c.lower()), None)
        l1 = next((c for c in b.columns if "l1" in c.lower() or "first" in c.lower()), None)
        if key and l1:
            df["first_language"] = df["speaker_id"].map(dict(zip(b[key].astype(str), b[l1].astype(str))))
    return finalize(df, "edacc")


def build_from_csv(raw: Path, corpus: str, seed: int) -> pd.DataFrame:
    root = raw / corpus
    src = root / "aes_manifest_input.csv"
    if not src.exists():
        raise FileNotFoundError(
            f"{corpus}: no native builder; provide {src} (see aes/data/builders.py docstring)")
    df = pd.read_csv(src)
    need = {"speaker_id", "audio_path", "ref_text"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{src} missing columns {missing}")
    df["speaker_id"] = df["speaker_id"].astype(str)
    df["audio_path"] = [str(p) if Path(p).is_absolute() else str(root / p) for p in df["audio_path"]]
    if "utt_id" not in df:
        df["utt_id"] = [f"{corpus}/{s}/{Path(p).stem}" for s, p in zip(df["speaker_id"], df["audio_path"])]
    else:
        df["utt_id"] = [f"{corpus}/{u}" for u in df["utt_id"].astype(str)]
    for c in ("start_s", "end_s"):
        if c not in df:
            df[c] = np.nan
    if "duration_s" not in df:
        df["duration_s"] = [(_duration(Path(p)) if np.isnan(s) else e - s)
                            for p, s, e in zip(df["audio_path"], df["start_s"], df["end_s"])]
    if corpus in EXTERNAL:
        df["split"] = "external"
    elif corpus == "sonos":
        if "split" not in df:
            off = df.get("official_split")
            if off is None:
                raise ValueError("sonos: need 'split' or 'official_split' (train/dev/test) column")
            df["split"] = off.map({"train": "development", "dev": "development", "test": "confirmation"})
        df["is_child"] = df.get("is_child", False)
    elif corpus == "cv_matched" and "split" not in df:
        df["split"] = ["development" if hash_unit("cv-split", seed, s) < 0.5 else "confirmation"
                       for s in df["speaker_id"]]
    keep = [c for c in df.columns if c != "official_split"]
    return finalize(df[keep], corpus)


def build(corpus: str, raw: Path, seed: int, **kw) -> pd.DataFrame:
    if corpus == "l2arctic":
        return build_l2arctic(raw, seed)
    if corpus == "cmu_arctic":
        return build_cmu_arctic(raw, seed)
    if corpus == "cmu_arctic_ext":
        return build_cmu_arctic_ext(raw, seed)
    if corpus == "coraal" and not (raw / "coraal" / "aes_manifest_input.csv").exists():
        return build_coraal(raw, seed, cap_hours=kw.get("coraal_cap_hours", 20.0))
    if corpus == "edacc" and not (raw / "edacc" / "aes_manifest_input.csv").exists():
        return build_edacc(raw, seed)
    return build_from_csv(raw, corpus, seed)
