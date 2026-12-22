"""Speech Accent Archive (GMU): every speaker reads the same paragraph; trained phoneticians wrote a
narrow IPA transcription of most readings (words separated by spaces).

This module holds the paragraph, a broad General American pronunciation of each of its 69 words
(used only to line transcribed words up with the paragraph), the IPA cleanup, the alignment of a
transcription to the paragraph, and the word labels:

  broad form    the IPA with diacritics, length marks and other modifier letters removed, plus a
                few equivalences (r/ɹ, g/ɡ, ɚ = əɹ ...): the phonemes, roughly what L2-ARCTIC's
                annotators judged.
  canonical     a non-native word whose broad form equals the broad form that at least
                `min_native` native speakers used for that word. Comparing with native readings,
                not with one dictionary, accepts every native variant (bɑb and bɒb for "Bob").
  narrow excess how far the word's full narrow transcription is from native readings of the same
                word (mean edit distance to native readings, minus the natives' own mean distance
                to each other). For canonical words this measures accent the phoneme labels do not
                show: aspiration, vowel length, nasalization, small vowel shifts.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

SENTENCES = [
    "Please call Stella.",
    "Ask her to bring these things with her from the store: six spoons of fresh snow peas, five thick "
    "slabs of blue cheese, and maybe a snack for her brother Bob.",
    "We also need a small plastic snake and a big toy frog for the kids.",
    "She can scoop these things into three red bags, and we will go meet her Wednesday at the train station.",
]

# broad General American forms, one per paragraph word, in order (alignment templates only)
BROAD_GA = (
    "pliz kɔl stɛlə "
    "æsk həɹ tu bɹɪŋ ðiz θɪŋz wɪθ həɹ fɹʌm ðə stɔɹ sɪks spunz əv fɹɛʃ snoʊ piz faɪv θɪk slæbz əv blu tʃiz ænd "
    "meɪbi ə snæk fɔɹ həɹ bɹʌðəɹ bɑb "
    "wi ɔlsoʊ nid ə smɔl plæstɪk sneɪk ænd ə bɪɡ tɔɪ fɹɑɡ fɔɹ ðə kɪdz "
    "ʃi kæn skup ðiz θɪŋz ɪntu θɹi ɹɛd bæɡz ænd wi wɪl ɡoʊ mit həɹ wɛnzdeɪ æt ðə tɹeɪn steɪʃən"
).split()

_EQUIV = [("ɚ", "əɹ"), ("ɝ", "əɹ"), ("ɜɹ", "əɹ"), ("ʧ", "tʃ"), ("ʤ", "dʒ"), ("r", "ɹ"), ("g", "ɡ"), ("ɫ", "l"), ("ɻ", "ɹ"),
          ("ʀ", "ɹ"), ("ʁ", "ɹ"), ("ɽ", "ɹ")]
_DROP = set("ʔ.ˈˌ|‖-_()")


def paragraph_words() -> list[tuple[int, int, str]]:
    """(sentence index, word index within the sentence, normalized word) for the whole paragraph."""
    from ..align.normalize import split_reference
    out = []
    for k, s in enumerate(SENTENCES):
        for i, w in enumerate(split_reference(s, "saa")[0]):
            out.append((k, i, w))
    assert len(out) == len(BROAD_GA), (len(out), len(BROAD_GA))
    return out


def ipa_tokens(text: str) -> list[str]:
    """Word tokens of an archive transcription file: the text inside [ ] (or the whole text), split on
    whitespace. Header lines such as 'Mandarin speaker 1' are outside the brackets."""
    t = unicodedata.normalize("NFC", text)
    m = re.findall(r"\[([^\]]*)\]", t, flags=re.S)
    body = " ".join(m) if m else t
    toks = [x.strip() for x in body.split()]
    return [x for x in toks if broad(x)]


def narrow(tok: str) -> str:
    """The transcription as written, decomposed so each diacritic counts as one symbol."""
    return "".join(c for c in unicodedata.normalize("NFD", tok) if not c.isspace() and c not in _DROP)


def broad(tok: str) -> str:
    """Phonemes only: drop combining marks, modifier letters (ʰ ʷ ˠ ː ˺ ...), glottal stops and
    punctuation; apply a few spelling equivalences."""
    out = []
    for c in unicodedata.normalize("NFD", tok):
        cat = unicodedata.category(c)
        if cat.startswith("M") or cat == "Lm" or cat == "Sk" or c in _DROP or c.isspace():
            continue
        out.append(c)
    b = "".join(out)
    for a, z in _EQUIV:
        b = b.replace(a, z)
    return b


def lev(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ndist(a: str, b: str) -> float:
    return lev(a, b) / max(len(a), len(b), 1)


GAP = 0.9      # cost of a paragraph word with no transcribed token, or a token with no word
JOIN = 0.15    # extra cost of a merge (one token = two words) or a split (two tokens = one word)


def align_to_paragraph(tokens: list[str], templates: list[str] = BROAD_GA) -> list[dict]:
    """Line transcription tokens up with the paragraph words (dynamic programming over broad forms).
    Moves: token=word, token=two words (merged; both words left unlabeled), two tokens=word (split;
    joined), word unread, extra token. Returns one dict per paragraph word: token (or None), cost, kind."""
    B = [broad(t) for t in tokens]
    n, m = len(templates), len(B)
    INF = 1e9
    D = np.full((n + 1, m + 1), INF)
    bp = np.zeros((n + 1, m + 1), dtype=np.int8)
    D[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, mv = INF, 0
            if i and j and D[i - 1, j - 1] + ndist(B[j - 1], templates[i - 1]) < best:
                best, mv = D[i - 1, j - 1] + ndist(B[j - 1], templates[i - 1]), 1
            if i >= 2 and j and D[i - 2, j - 1] + ndist(B[j - 1], templates[i - 2] + templates[i - 1]) + JOIN < best:
                best, mv = D[i - 2, j - 1] + ndist(B[j - 1], templates[i - 2] + templates[i - 1]) + JOIN, 2
            if i and j >= 2 and D[i - 1, j - 2] + ndist(B[j - 2] + B[j - 1], templates[i - 1]) + JOIN < best:
                best, mv = D[i - 1, j - 2] + ndist(B[j - 2] + B[j - 1], templates[i - 1]) + JOIN, 3
            if i and D[i - 1, j] + GAP < best:
                best, mv = D[i - 1, j] + GAP, 4
            if j and D[i, j - 1] + GAP < best:
                best, mv = D[i, j - 1] + GAP, 5
            D[i, j], bp[i, j] = best, mv
    out = [None] * n
    i, j = n, m
    while i > 0 or j > 0:
        mv = bp[i, j]
        if mv == 1:
            out[i - 1] = {"token": tokens[j - 1], "cost": ndist(B[j - 1], templates[i - 1]), "kind": "match"}
            i, j = i - 1, j - 1
        elif mv == 2:
            for k in (i - 2, i - 1):
                out[k] = {"token": None, "cost": np.nan, "kind": "merged"}
            i, j = i - 2, j - 1
        elif mv == 3:
            tok = tokens[j - 2] + tokens[j - 1]
            out[i - 1] = {"token": tok, "cost": ndist(broad(tok), templates[i - 1]), "kind": "split"}
            i, j = i - 1, j - 2
        elif mv == 4:
            out[i - 1] = {"token": None, "cost": np.nan, "kind": "unread"}
            i -= 1
        else:
            j -= 1
    return out


def word_table(transcripts: dict[str, str], natives: set[str], max_cost: float = 0.6) -> pd.DataFrame:
    """One row per (speaker, paragraph word) with the aligned token, its broad and narrow forms.
    A token whose distance to the template exceeds max_cost is treated as unaligned (label left empty)."""
    para = paragraph_words()
    rows = []
    for spk, text in transcripts.items():
        al = align_to_paragraph(ipa_tokens(text))
        for p, ((k, i, w), a) in enumerate(zip(para, al)):
            ok = a["token"] is not None and a["cost"] <= max_cost
            rows.append({"speaker": spk, "native": spk in natives, "para_idx": p, "sent": k, "ref_idx": i,
                         "word": w, "kind": a["kind"] if ok or a["token"] is None else "far",
                         "align_cost": a["cost"], "token": a["token"] if ok else None,
                         "broad": broad(a["token"]) if ok else None, "narrow": narrow(a["token"]) if ok else None})
    return pd.DataFrame(rows)


def label_words(W: pd.DataFrame, min_native: int = 2) -> pd.DataFrame:
    """Add deviant (0 canonical / 1 deviant / NaN unlabeled) for non-native rows, and narrow_excess."""
    W = W.copy()
    nat = W[W.native & W.broad.notna()]
    forms = nat.groupby(["para_idx", "broad"]).size()
    ok_forms = {(p, b) for (p, b), c in forms.items() if c >= min_native}
    nat_narrow = nat.groupby("para_idx").narrow.apply(list).to_dict()
    # natives' own typical distance to other natives, per word (a baseline for narrow_excess)
    base = {}
    for p, L in nat_narrow.items():
        if len(L) < 3:
            continue
        L = L[:60]
        base[p] = float(np.mean([np.mean([ndist(a, b) for b in L if b is not a]) for a in L]))
    dev, exc = [], []
    for r in W.itertuples():
        if r.broad is None or (isinstance(r.broad, float) and np.isnan(r.broad)):
            dev.append(np.nan)
            exc.append(np.nan)
            continue
        dev.append(np.nan if r.native else float((r.para_idx, r.broad) not in ok_forms))
        L = nat_narrow.get(r.para_idx, [])[:60]
        exc.append(float(np.mean([ndist(r.narrow, b) for b in L]) - base[r.para_idx])
                   if r.para_idx in base and L else np.nan)
    W["deviant"] = dev
    W["narrow_excess"] = exc
    return W
