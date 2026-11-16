"""Word alignment with jiwer and per-hypothesis-word labels."""
from __future__ import annotations

from dataclasses import dataclass

import jiwer


@dataclass
class AlignResult:
    # per hypothesis word (normalized, non-empty)
    label: list[int]           # 1 correct, 0 wrong
    error_type: list[str]      # hit | sub | ins
    ref_word: list[str | None]  # reference word for hits and subs
    ref_idx: list[int | None]   # reference word index for hits and subs
    # deletions: (ref_idx, ref_word, index of preceding hypothesis word or -1)
    deletions: list[tuple[int, str, int]]
    hits: int
    subs: int
    ins: int
    dels: int


def align_words(ref: list[str], hyp: list[str]) -> AlignResult:
    n_h = len(hyp)
    label = [0] * n_h
    etype = ["ins"] * n_h
    rword: list[str | None] = [None] * n_h
    ridx: list[int | None] = [None] * n_h
    dels: list[tuple[int, str, int]] = []
    if not ref and not hyp:
        return AlignResult([], [], [], [], [], 0, 0, 0, 0)
    if not ref:
        return AlignResult(label, etype, rword, ridx, [], 0, 0, n_h, 0)
    if not hyp:
        return AlignResult([], [], [], [], [(i, w, -1) for i, w in enumerate(ref)], 0, 0, 0, len(ref))

    out = jiwer.process_words(" ".join(ref), " ".join(hyp))
    for ch in out.alignments[0]:
        if ch.type == "equal" or ch.type == "substitute":
            for k in range(ch.hyp_end_idx - ch.hyp_start_idx):
                h, r = ch.hyp_start_idx + k, ch.ref_start_idx + k
                is_hit = ch.type == "equal"
                label[h], etype[h] = (1, "hit") if is_hit else (0, "sub")
                rword[h], ridx[h] = ref[r], r
        elif ch.type == "insert":
            pass  # defaults already say ins
        elif ch.type == "delete":
            for r in range(ch.ref_start_idx, ch.ref_end_idx):
                dels.append((r, ref[r], ch.hyp_start_idx - 1))
        else:
            raise ValueError(ch.type)
    res = AlignResult(label, etype, rword, ridx, dels, out.hits, out.substitutions, out.insertions, out.deletions)
    # internal consistency
    assert res.hits == sum(e == "hit" for e in etype)
    assert res.subs == sum(e == "sub" for e in etype)
    assert res.ins == sum(e == "ins" for e in etype)
    assert res.dels == len(dels)
    return res


def corpus_counts(refs: list[list[str]], hyps: list[list[str]]) -> dict[str, int]:
    """jiwer corpus totals over utterances with a non-empty reference (A2)."""
    keep = [(r, h) for r, h in zip(refs, hyps) if r]
    if not keep:
        return {"hits": 0, "subs": 0, "ins": 0, "dels": 0}
    rs = [" ".join(r) for r, _ in keep]
    hs = [" ".join(h) for _, h in keep]
    # jiwer cannot take empty hypothesis strings inside a list in all versions; count those manually
    tot = {"hits": 0, "subs": 0, "ins": 0, "dels": 0}
    nonempty = [(r, h) for r, h in zip(rs, hs) if h]
    for r, h in zip(rs, hs):
        if not h:
            tot["dels"] += len(r.split())
    if nonempty:
        out = jiwer.process_words([r for r, _ in nonempty], [h for _, h in nonempty])
        tot["hits"] += out.hits
        tot["subs"] += out.substitutions
        tot["ins"] += out.insertions
        tot["dels"] += out.deletions
    return tot
