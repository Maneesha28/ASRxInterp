"""5.2 Error instances and (source A, target B) pairs, plus placebo sources."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..io import hash_unit


def mine_pairs(fp: pd.DataFrame, ref_group: str, seed: int, max_instances: int, per_side: int,
               only_free_errors: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (instances, pairs).

    Instance: (sentence, word, speaker B wrong there). Instances go to development if B is a
    development speaker and the sentence is in hash-half A, to confirmation if B is a
    confirmation speaker and the sentence is in hash-half B; others are dropped.
    Sources: up to `per_side` speakers from the reference group and from B's own group,
    right at that word, from B's split. Pairs are tagged cross- or within-group.
    """
    fp = fp.copy()
    half_a = fp.sentence_id.map(lambda s: hash_unit("pair-sent", seed, s) < 0.5)
    fp["pair_split"] = np.where((fp.split == "development") & half_a, "development",
                                np.where((fp.split == "confirmation") & ~half_a, "confirmation", None))
    inst = fp[fp.wrong & fp.pair_split.notna() & fp.group.notna()]
    if only_free_errors:
        inst = inst[inst.free_error]
    # cap, stratified by group
    groups = sorted(inst.group.unique())
    if len(inst) > max_instances and groups:
        cap = max_instances // len(groups)
        inst = inst.assign(_h=[hash_unit("cap", seed, u, w) for u, w in zip(inst.utt_id, inst.word_i)])
        inst = inst.sort_values("_h").groupby("group", group_keys=False).head(cap).drop(columns="_h")
    inst = inst.reset_index(drop=True)
    inst["instance_id"] = np.arange(len(inst))
    right = fp[fp.right & fp.group.notna()]
    rk = right.groupby(["sentence_id", "word_i", "split"])
    pairs = []
    for r in inst.itertuples():
        try:
            cand = rk.get_group((r.sentence_id, r.word_i, r.split))
        except KeyError:
            continue
        cand = cand[cand.spk != r.spk]
        sides = [("reference", cand[cand.group == ref_group])]
        if r.group != ref_group:
            sides.append(("own", cand[cand.group == r.group]))
        for side, c in sides:
            c = c.assign(_h=[hash_unit("src", seed, r.instance_id, s) for s in c.spk]).sort_values("_h").head(per_side)
            for a in c.itertuples():
                pairs.append({"instance_id": r.instance_id, "sentence_id": r.sentence_id, "word_i": r.word_i,
                              "t": r.t, "k": r.k, "k_end": r.k_end, "c_tok": r.c_tok, "b_tok": r.argmax_tok,
                              "utt_B": r.utt_id, "spk_B": r.spk, "group_B": r.group, "utt_A": a.utt_id,
                              "spk_A": a.spk, "group_A": a.group, "split": r.pair_split,
                              "pair_type": "within" if a.group == r.group else "cross", "source_side": side,
                              "free_error_B": getattr(r, "free_error", np.nan)})
    P = pd.DataFrame(pairs)
    if len(P):
        P["pair_id"] = np.arange(len(P))
    return inst, P


def assign_placebos(P: pd.DataFrame, fp: pd.DataFrame, canon: dict[str, list[int]], seed: int) -> pd.DataFrame:
    """Placebo source: the same speaker A reading a different sentence on which A is right
    somewhere, whose canonical sequence is long enough to have position t."""
    if not len(P):
        return P
    right_utts = fp[fp.right].groupby("spk")[["utt_id", "sentence_id"]].apply(
        lambda d: d.drop_duplicates("utt_id").to_numpy().tolist()).to_dict()
    out_utt, out_sid = [], []
    for r in P.itertuples():
        cands = [(u, s) for u, s in right_utts.get(r.spk_A, []) if s != r.sentence_id and len(canon[s]) > r.t + 1]
        if not cands:
            out_utt.append(None)
            out_sid.append(None)
            continue
        u, s = min(cands, key=lambda us: hash_unit("placebo", seed, r.pair_id, us[0]))
        out_utt.append(u)
        out_sid.append(s)
    return P.assign(utt_P=out_utt, sentence_P=out_sid)
