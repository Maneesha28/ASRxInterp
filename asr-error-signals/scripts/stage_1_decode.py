#!/usr/bin/env python
"""Stages 1 and 2 in one GPU pass: decode, align, label, extract hidden states, ablations.

  --list-shards          print the number of shards (for SLURM arrays) and exit
  --shard all|N|A-B      process shard(s); finished shards are skipped
  --benchmark N          time N utterances, print projected GPU-hours, compare to budget
"""
from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from aes.config import load_config
from aes.decode.driver import load_ablation_refs, make_runner, run_shard, shard_done, shard_plan
from aes.io import write_json
from aes.runlog import EXIT_BUDGET, EXIT_OK, Report, seed_everything


def parse_shards(spec: str, n: int) -> list[int]:
    if spec == "all":
        return list(range(n))
    if "-" in spec:
        a, b = spec.split("-")
        return [i for i in range(int(a), int(b) + 1) if i < n]
    return [int(x) for x in spec.split(",") if int(x) < n]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", default="all")
    ap.add_argument("--list-shards", action="store_true")
    ap.add_argument("--benchmark", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)
    plan = shard_plan(cfg)
    if args.list_shards:
        print(len(plan))
        return EXIT_OK

    runner = make_runner(cfg)
    abl = load_ablation_refs(cfg)

    if args.benchmark:
        rep = Report("1_benchmark", cfg, title=f"Throughput benchmark ({args.benchmark} utterances)")
        allutts = pd.concat([p[2] for p in plan])
        bench = allutts.sample(n=min(args.benchmark, len(allutts)), random_state=cfg.seed)
        # warm-up batch so CUDA initialisation is not timed
        run_shard(cfg, runner, "benchmark", 0, bench.head(cfg.batch_size), abl, write=False)
        t0 = time.time()
        st = run_shard(cfg, runner, "benchmark", 0, bench, abl, write=False)
        el = time.time() - t0
        rate = len(bench) / el
        hours = len(allutts) / rate / 3600
        budget = cfg.budget.get("stage12_gpu_hours")
        info = {"n_bench": len(bench), "seconds": el, "utt_per_s": rate, "total_utts": len(allutts),
                "projected_gpu_hours": hours, "budget_gpu_hours": budget, "device": st["device"]}
        write_json(info, rep.dir / "benchmark.json")
        print(f"[1] BENCHMARK {rate:.2f} utt/s -> projected {hours:.2f} GPU-hours for {len(allutts)} utterances "
              f"(budget line: {budget})", flush=True)
        rep.add("Benchmark", "\n".join(f"- {k}: {v}" for k, v in info.items()))
        if budget is not None and hours > budget:
            rep.budget_exceeded = True
            rep.check("projected GPU-hours within budget line", False,
                      f"{hours:.2f} > {budget}; ground rule 8: ask the human before running")
        else:
            rep.check("projected GPU-hours within budget line", True if budget is not None else None,
                      f"{hours:.2f} h (budget {budget})")
        return rep.finish()

    todo = parse_shards(args.shard, len(plan))
    for gi in todo:
        corpus, i, df = plan[gi]
        if shard_done(cfg, corpus, i):
            print(f"[1] {corpus} shard {i}: done, skipping", flush=True)
            continue
        st = run_shard(cfg, runner, corpus, i, df, abl)
        print(f"[1] {corpus} shard {i}: wrote {st['n_words']} words, {st['utt_per_s']:.2f} utt/s", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
