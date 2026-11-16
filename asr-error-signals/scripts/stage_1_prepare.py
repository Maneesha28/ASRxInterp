#!/usr/bin/env python
"""Stage 1/2 preparation (once per model):
  1. print the installed model's module tree and confirm the hook names the plan uses;
  2. compute the ablation reference encodings (30 s silence; mean encoder output over
     n_avg_utts random development utterances) for Whisper models.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import torch

from aes.config import load_config
from aes.decode.driver import ablation_ref_path, corpus_utts, loader, make_runner
from aes.io import hash_unit
from aes.runlog import Report, seed_everything


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    rep = Report("1_prepare", cfg, title="Module tree and ablation references")
    runner = make_runner(cfg)
    tree = str(runner.model)
    (rep.dir / "module_tree.txt").write_text(tree)
    rep.add("Module tree", f"Full tree in `module_tree.txt` ({len(tree.splitlines())} lines).")
    if cfg.family == "whisper":
        m = runner.model
        names_ok = all(hasattr(m.model, "encoder") and hasattr(m.model.decoder.layers[0], a)
                       for a in ("self_attn", "encoder_attn", "fc2")) and hasattr(m, "proj_out") \
            and hasattr(m.model.decoder.layers[0].encoder_attn, "out_proj")
        rep.check("hook names (encoder, layers[l].self_attn/.encoder_attn/.fc2, encoder_attn.out_proj, proj_out)",
                  names_ok, f"decoder layers={runner.n_dec}, d_model={runner.d}")
        if cfg.ablation["enabled"]:
            out = ablation_ref_path(cfg)
            if out.exists():
                rep.add("Ablation refs", f"exists: `{out}` (delete to recompute)")
            else:
                sil = runner.silence_encoding()
                dev = pd.concat([corpus_utts(cfg, c) for c in cfg.corpora])
                dev = dev[dev.split == "development"].copy()
                dev["_h"] = [hash_unit("avg-audio", cfg.seed, u) for u in dev.utt_id]
                dev = dev.sort_values("_h").head(cfg.ablation["n_avg_utts"])
                acc, n = None, 0
                for rows, audios, _ in loader(cfg, dev):
                    enc, _ = runner.encode(runner.features(audios))
                    s = enc.float().sum(0).cpu()
                    acc = s if acc is None else acc + s
                    n += enc.shape[0]
                avg = (acc / n)[None]
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".pt.tmp")
                torch.save({"sil": sil, "avg": avg, "n_avg": n, "avg_utts": list(dev.utt_id)}, tmp)
                tmp.replace(out)
                rep.check("average-audio reference size", n == min(cfg.ablation["n_avg_utts"], len(dev)),
                          f"{n} development utterances averaged (target {cfg.ablation['n_avg_utts']})")
                if n < cfg.ablation["n_avg_utts"]:
                    rep.deviation(f"Average-audio reference uses {n} utterances, fewer than the planned "
                                  f"{cfg.ablation['n_avg_utts']}, because only {len(dev)} development utterances exist.")
    return rep.finish()


if __name__ == "__main__":
    sys.exit(main())
