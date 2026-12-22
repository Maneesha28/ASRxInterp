#!/usr/bin/env python
"""Stage 13 (exploratory, Whisper, GPU): is there a direction in the encoder that carries the accent
penalty, and does removing it close the gap?

Stages 10-12 placed the penalty on correctly pronounced accented words upstream of the decoder, in
what the encoder produces for the word's own sound. This stage looks for it there.

1. collect  Encoder output of chosen layers for every word of the annotated L2-ARCTIC utterances and
            the native utterances of the same sentences, averaged over the word's frames (word times
            from Stage 12's forced alignment; one encoder frame = 20 ms).
2. directions (from DEVELOPMENT speakers only), per layer:
     accent_k1   the mean difference between correctly pronounced non-native words (C) and native
                 readings of the same word at the same position (N), averaged over positions
     accent_k8   the 8 main directions of those per-position differences (a subspace)
     probe_k1    an accent-identification probe (logistic regression native vs non-native on all
                 words), the kind of direction earlier steering work shifted along
     random_k8   8 random directions (control for generic damage)
3. intervene  During decoding, every speech frame (first word start - 0.1 s to last word end + 0.1 s)
            has its coordinates in the chosen subspace set to the native average; nothing else
            changes. This needs no knowledge of who is speaking. Decoded: CONFIRMATION speakers only
            (held out from the direction estimate). Base (no change) is decoded the same way.
4. outcomes  Stage 8's P1 (C - N at matched positions) per condition, its paired change from base,
            and the change in native and canonical error rates (two-level bootstrap). Also, on
            confirmation speakers, how far C sits from N along each direction, and the probe's accuracy.

Reading it: if accent_k1/k8 lowers P1 clearly more than random_k8, without raising native errors, the
penalty is carried by a specific encoder direction. If probe_k1 does less, the direction that
identifies accent is not the one that causes errors, which is why shifting along accent probes did
not help in earlier work.

Usage: python scripts/stage_13_encoder_direction.py --config configs/pilot_whisper_large_v3.yaml
       [--layers 0.5 0.75 1.0] [--directions accent_k1 accent_k8 probe_k1 random_k8] [--analyze-only]
"""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_8_accent_penalty as s8  # noqa: E402
import stage_11_intervene as s11  # noqa: E402

from aes.config import load_config  # noqa: E402
from aes.data.audio import load_audio  # noqa: E402
from aes.data.manifest import load_manifests  # noqa: E402
from aes.decode.driver import corpus_utts, make_runner, run_shard, words_shard_dir  # noqa: E402
from aes.io import write_json, write_table  # noqa: E402
from aes.runlog import Report, seed_everything  # noqa: E402

FPS = 50                 # Whisper encoder frames per second
DEFAULT_DEPTHS = [0.5, 0.75, 1.0]
DEFAULT_DIRS = ["accent_k1", "accent_k8", "probe_k1", "random_k8"]


def sdir(cfg) -> Path:
    return cfg.paths.outputs / "stage13" / cfg.model_tag


def layer_of(depth: float, n_enc: int) -> int:
    """Encoder block index (0-based) at a depth fraction; 1.0 = the last block."""
    return max(0, min(n_enc - 1, int(round(depth * n_enc)) - 1))


def block_output(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def with_output(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else h


# ------------------------------------------------------------------ data
def word_times(cfg) -> pd.DataFrame:
    f = cfg.paths.outputs / "splice" / "alignments.parquet"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run Stage 12's align step first (bash chpc/7_splice.sh)")
    return pd.read_parquet(f, columns=["utt_id", "ref_idx", "start", "end"])


def word_rows(cfg, rep) -> pd.DataFrame:
    """Matched-position words (C, D, N) with word times and split."""
    ref, _ = s8.classified_words(cfg, rep, "all")
    m, _, _ = s8.matched_positions(ref)
    m = m.merge(word_times(cfg), on=["utt_id", "ref_idx"], how="inner")
    return m


def eval_subset(cfg, m: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Confirmation speakers: annotated L2-ARCTIC utterances and native utterances of the same sentences."""
    man = load_manifests(cfg.paths, cfg.corpora)
    conf = man[man.split == "confirmation"]
    ann = conf[(conf.corpus == "l2arctic") & conf.has_phone_annotation.fillna(False).astype(bool)]
    sids = set(ann.sentence_id)
    out = {}
    for c in cfg.corpora:
        u = corpus_utts(cfg, c)
        u = u[u.utt_id.isin(set(conf.utt_id))]
        u = u[u.utt_id.isin(set(ann.utt_id))] if c == "l2arctic" else u[u.native.astype(bool) & u.sentence_id.isin(sids)]
        out[c] = u.reset_index(drop=True)
    return out


# ------------------------------------------------------------------ step 1: collect word vectors
@torch.no_grad()
def collect(cfg, runner, m: pd.DataFrame, layers: list[int], bs: int) -> dict[int, dict]:
    man = load_manifests(cfg.paths, cfg.corpora).set_index("utt_id")
    utts = sorted(set(m.utt_id))
    by_utt = {u: g for u, g in m.groupby("utt_id")}
    enc = runner.model.model.encoder
    cap: dict[int, torch.Tensor] = {}
    hooks = [enc.layers[l].register_forward_hook(lambda mod, i, o, l=l: cap.__setitem__(l, block_output(o)))
             for l in layers]
    rows, vecs = [], {l: [] for l in layers}
    try:
        for a in range(0, len(utts), bs):
            ids = utts[a:a + bs]
            audios = [load_audio(man.loc[u, "audio_path"], man.loc[u, "start_s"], man.loc[u, "end_s"]) for u in ids]
            enc(runner.features(audios))
            for b, u in enumerate(ids):
                g = by_utt[u]
                for r in g.itertuples():
                    f0 = int(np.floor(r.start * FPS))
                    f1 = max(f0 + 1, int(np.ceil(r.end * FPS)))
                    rows.append((u, r.ref_idx, r.cls, r.key, r.split, r.spk))
                    for l in layers:
                        vecs[l].append(cap[l][b, f0:min(f1, 1500)].float().mean(0).cpu().numpy().astype(np.float16))
            if (a // bs) % 20 == 0:
                print(f"[13] collect {a + len(ids)}/{len(utts)} utterances", flush=True)
    finally:
        for h in hooks:
            h.remove()
    W = pd.DataFrame(rows, columns=["utt_id", "ref_idx", "cls", "key", "split", "spk"])
    out = {}
    for l in layers:
        out[l] = {"W": W, "X": np.stack(vecs[l])}
        np.save(sdir(cfg) / f"vectors_L{l}.npy", out[l]["X"])
    write_table(W, sdir(cfg) / "vector_rows")
    return out


def load_vectors(cfg, layers):
    W = pd.read_parquet(sdir(cfg) / "vector_rows.parquet")
    return {l: {"W": W, "X": np.load(sdir(cfg) / f"vectors_L{l}.npy")} for l in layers}


# ------------------------------------------------------------------ step 2: directions
def per_key_diffs(W: pd.DataFrame, X: np.ndarray, a="C", b="N"):
    """Per matched position: mean(a) - mean(b), and the weight nA*nB/(nA+nB)."""
    D, w = [], []
    for k, g in W[W.cls.isin([a, b])].groupby("key"):
        ia, ib = g.index[g.cls == a], g.index[g.cls == b]
        if len(ia) and len(ib):
            D.append(X[ia].astype(np.float64).mean(0) - X[ib].astype(np.float64).mean(0))
            w.append(len(ia) * len(ib) / (len(ia) + len(ib)))
    return np.array(D), np.array(w)


def orthonormal(U: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(U.T)
    return q.T


def directions(W: pd.DataFrame, X: np.ndarray, seed: int) -> tuple[dict, dict]:
    """Directions from development rows. Returns {name: U [k, d]} and the native mean."""
    dev = (W.split == "development").to_numpy()
    Wd, Xd = W[dev].reset_index(drop=True), X[dev]
    D, w = per_key_diffs(Wd, Xd)
    mean_diff = (w[:, None] * D).sum(0) / w.sum()
    _, _, Vt = np.linalg.svd(np.sqrt(w)[:, None] * D, full_matrices=False)
    from sklearn.linear_model import LogisticRegression
    Xs = Xd.astype(np.float64)
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    y = (Wd.cls != "N").to_numpy().astype(int)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit((Xs - mu) / sd, y)
    probe = clf.coef_[0] / sd
    rng = np.random.default_rng(seed)
    U = {"accent_k1": mean_diff[None] / np.linalg.norm(mean_diff),
         "accent_k8": orthonormal(Vt[:8]),
         "probe_k1": probe[None] / np.linalg.norm(probe),
         "random_k8": orthonormal(rng.standard_normal((8, X.shape[1])))}
    nat_mean = Xs[(Wd.cls == "N").to_numpy()].mean(0)
    info = {"probe": clf, "probe_mu": mu, "probe_sd": sd, "n_dev_keys": len(D)}
    return {k: v.astype(np.float32) for k, v in U.items()}, {"nat_mean": nat_mean.astype(np.float32), **info}


def diagnostics(W, X, U, info, layer) -> list[dict]:
    """On confirmation rows: C - N gap along each direction (matched positions), probe accuracy, cosines."""
    conf = (W.split == "confirmation").to_numpy()
    Wc, Xc = W[conf].reset_index(drop=True), X[conf].astype(np.float64)
    D, w = per_key_diffs(Wc, Xc)
    out = []
    for name, u in U.items():
        proj = D @ u.T.astype(np.float64)                          # [keys, k]
        gap = float(np.sqrt(((w[:, None] * proj).sum(0) / w.sum()) @ ((w[:, None] * proj).sum(0) / w.sum())))
        out.append({"layer": layer, "direction": name, "conf_gap_along": gap,
                    "conf_gap_total": float(np.linalg.norm((w[:, None] * D).sum(0) / w.sum()))})
    if len(Wc):
        y = (Wc.cls != "N").to_numpy().astype(int)
        acc = float((info["probe"].predict((Xc - info["probe_mu"]) / info["probe_sd"]) == y).mean())
        cos = float(U["accent_k1"][0] @ U["probe_k1"][0])
        for r in out:
            r.update(probe_conf_accuracy=acc, cos_accent_probe=cos)
    return out


# ------------------------------------------------------------------ step 3: intervene
class SpeechMask:
    """Per batch, which encoder frames are speech (from the word times); set before each batch."""
    def __init__(self, times: pd.DataFrame):
        g = times.groupby("utt_id")
        self.span = {u: (float(s), float(e)) for u, s, e in zip(g.start.min().index, g.start.min(), g.end.max())}
        self.mask = None

    def set(self, utt_ids, device):
        m = torch.zeros(len(utt_ids), 1500, 1, device=device)
        for b, u in enumerate(utt_ids):
            s, e = self.span.get(u, (0.0, 30.0))
            m[b, max(0, int((s - 0.1) * FPS)):min(1500, int(np.ceil((e + 0.1) * FPS)))] = 1
        self.mask = m


@contextmanager
def subspace_to_native(runner, layer: int, U: np.ndarray | None, nat_mean: np.ndarray | None, sm: SpeechMask):
    """Set speech frames' coordinates in span(U) to the native mean at encoder block `layer`."""
    if U is None:
        yield
        return
    enc = runner.model.model.encoder
    Ut = torch.tensor(U, device=runner.device, dtype=torch.float32)
    mu = torch.tensor(nat_mean, device=runner.device, dtype=torch.float32)

    def hook(mod, i, o):
        h = block_output(o)
        hf = h.float()
        delta = ((hf - mu) @ Ut.T) @ Ut                            # component of (h - native mean) in span(U)
        m = sm.mask[: h.shape[0], : h.shape[1]]
        return with_output(o, (hf - m * delta).to(h.dtype))
    orig = runner.process_batch

    def pb(rows, *a, **k):
        sm.set([r["utt_id"] for r in rows], runner.device)
        return orig(rows, *a, **k)
    h = enc.layers[layer].register_forward_hook(hook)
    runner.process_batch = pb
    try:
        yield
    finally:
        h.remove()
        runner.process_batch = orig


def decode(cfg_c, runner, subset):
    n = int(cfg_c.utts_per_shard)
    for corpus, df in subset.items():
        for i, a in enumerate(range(0, len(df), n)):
            if words_shard_dir(cfg_c, corpus, i).exists():
                print(f"[13] {cfg_c.words_tag} {corpus} shard {i}: done, skipping", flush=True)
                continue
            st = run_shard(cfg_c, runner, corpus, i, df.iloc[a:a + n], None)
            print(f"[13] {cfg_c.words_tag} {corpus} shard {i}: {st['n_words']} words, {st['utt_per_s']:.2f} utt/s",
                  flush=True)


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", nargs="*", type=float, default=None, help="depth fractions of the encoder")
    ap.add_argument("--directions", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--shard", default="all", help="unused; accepted for interface uniformity")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    nb = args.n_boot or cfg.probes["n_boot"]
    st13 = cfg.get("stage13") or {}
    depths = args.layers or st13.get("layers") or DEFAULT_DEPTHS
    dirs = args.directions or st13.get("directions") or DEFAULT_DIRS
    rep = Report("13", cfg, title="An encoder direction for the accent penalty?")
    rep.add("Status", "**Exploratory.** See the script's docstring for the design and how to read it.")
    if cfg.family != "whisper":
        rep.add("Skipped", "Whisper only.")
        return rep.finish()
    sdir(cfg).mkdir(parents=True, exist_ok=True)
    m = word_rows(cfg, rep)
    rep.add("Words", f"{len(m)} matched-position words with word times; development: "
                     f"{int((m.split == 'development').sum())}, confirmation: {int((m.split == 'confirmation').sum())}.")

    runner = None if args.analyze_only else make_runner(cfg)
    if runner is not None:
        n_enc = runner.n_enc
    else:
        from transformers import AutoConfig
        n_enc = AutoConfig.from_pretrained(cfg.model).encoder_layers
    layers = sorted({layer_of(d, n_enc) for d in depths})
    rep.add("Layers", f"encoder blocks {layers} of {n_enc} (depths {depths}).")

    V = collect(cfg, runner, m, layers, args.batch_size) if runner is not None and not \
        all((sdir(cfg) / f"vectors_L{l}.npy").exists() for l in layers) else load_vectors(cfg, layers)
    dirs_by_layer, diag = {}, []
    for l in layers:
        W, X = V[l]["W"], V[l]["X"]
        U, info = directions(W, X, cfg.seed + l)
        dirs_by_layer[l] = (U, info["nat_mean"])
        diag += diagnostics(W, X, U, info, l)
    Dg = pd.DataFrame(diag)
    write_table(Dg, rep.dir / "directions")
    rep.add_table("Directions, checked on held-out (confirmation) speakers", Dg.round(4),
                  note="conf_gap_along: length of the C - N difference (matched positions) inside each direction's "
                       "span; conf_gap_total: length of the whole difference. probe_conf_accuracy: native vs "
                       "non-native accuracy of the probe on held-out speakers. cos_accent_probe: cosine between the "
                       "accent_k1 and probe directions.")

    subset = eval_subset(cfg, m)
    rep.add("Decoded (confirmation speakers)", ", ".join(f"{c}: {len(d)}" for c, d in subset.items()))
    sm = SpeechMask(word_times(cfg))
    conds = [("base", None, None)] + [(f"{d}_L{l}", l, d) for l in layers for d in dirs]
    tables = {}
    for name, l, d in conds:
        tag = f"{cfg.model_tag}__enc_{name}"
        cfg_c = s11.condition_cfg(cfg, tag)
        if runner is not None:
            U, mu = (dirs_by_layer[l][0][d], dirs_by_layer[l][1]) if l is not None else (None, None)
            with subspace_to_native(runner, l if l is not None else 0, U, mu, sm):
                decode(cfg_c, runner, subset)
        sub = Report("13", cfg_c, title="")
        ref, _ = s8.classified_words(cfg_c, sub, "all")
        mm, _, _ = s8.matched_positions(ref)
        tables[name] = mm
    base = tables["base"]
    res = []
    for name, l, d in conds:
        mm = tables[name]
        if name != "base":
            mm = mm.merge(base[["utt_id", "ref_idx", "key_code"]].rename(columns={"key_code": "_k"}),
                          on=["utt_id", "ref_idx"], how="inner")
            mm["key_code"] = mm.pop("_k")
        r = s11.outcomes(base, mm, nb, cfg.seed, name == "base")
        res.append({"condition": name, "layer": l, "direction": d, **r})
        print(f"[13] {name}: P1 {r['P1']:.4f}", flush=True)
    T = pd.DataFrame(res)
    write_table(T, rep.dir / "conditions")

    # base must decode like the plain model on the same utterances (m holds the plain model's errors)
    j = base[["utt_id", "ref_idx", "err"]].merge(m[["utt_id", "ref_idx", "err"]], on=["utt_id", "ref_idx"],
                                                 suffixes=("", "_plain"))
    agree = float((j.err == j.err_plain).mean()) if len(j) else float("nan")
    rep.check("base decode agrees with the plain model, word by word", agree >= 0.99,
              f"{agree:.4f} over {len(j)} words", kind="info", blocking=False)

    show = ["condition", "P1", "P1_lo", "P1_hi", "dP1", "dP1_lo", "dP1_hi", "err_N", "d_err_N", "d_err_N_lo",
            "d_err_N_hi", "err_C", "d_err_C", "d_err_C_lo", "d_err_C_hi"]
    rep.add_table("Accent penalty (P1) after setting each subspace to the native average (confirmation speakers)",
                  T[[c for c in show if c in T]].round(4),
                  note="P1 = canonical non-native minus native error at matched positions. dP1 = paired change from "
                       "base. d_err_N / d_err_C = change in native / canonical non-native error. Two-level bootstrap.")
    b = T[T.condition == "base"].iloc[0]
    lines = [f"Base P1 on held-out speakers: {b.P1:.4f} [{b.P1_lo:.4f}, {b.P1_hi:.4f}]."]
    for l in layers:
        g = T[T.layer == l].set_index("direction")
        parts = []
        for d in dirs:
            if d in g.index:
                r = g.loc[d]
                parts.append(f"{d} {r.dP1:+.4f} [{r.dP1_lo:+.4f}, {r.dP1_hi:+.4f}] (natives {r.d_err_N:+.4f})")
        lines.append(f"Layer {l}: change in P1: " + "; ".join(parts) + ".")
        if {"accent_k8", "random_k8"} <= set(g.index):
            a, rnd = g.loc["accent_k8"], g.loc["random_k8"]
            if a.dP1_hi < 0 and a.dP1 < rnd.dP1 and a.d_err_N <= 0.002:
                lines.append(f"At layer {l} the accent subspace closes part of the gap ({a.dP1 / b.P1:.0%} of P1) "
                             f"without hurting native speech, beyond what random directions do.")
    rep.add("Verdict", "\n\n".join(lines))
    write_json({"verdict": lines, "conditions": T.to_dict("records"), "directions": Dg.to_dict("records"),
                "layers": layers}, rep.dir / "summary.json")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
