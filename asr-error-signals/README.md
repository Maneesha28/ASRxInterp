# asr-error-signals

Pipeline for *Proposal B: Group Invariance of Internal Error Signals in ASR*. It runs frozen
ASR models (Whisper small/medium/large-v3, wav2vec2-large-960h) over existing corpora and covers:

| Stage | Script | What it does | Acceptance tests |
| --- | --- | --- | --- |
| 0 | `stage_0_manifests.py` | manifests, speaker splits, count table | split overlap, parallel sentence ids |
| 1+2 | `stage_1_prepare.py`, `stage_1_decode.py`, `stage_1_finalize.py` | greedy decode, word labels, confidences; teacher-forced hidden states (`pre`/`post`), audio ablations | A1–A5, B1–B4 |
| 3 | `stage_3_probes.py` | layer sweep, error probes vs B-out/B-lex/B-ac/B-all, control task, sentence control | C1–C3, gate G1 |
| 4 | `stage_4_transfer.py` | transfer matrix, noise/rotation, geometry, shift, distance, controls | D1–D3 |
| 5 | `stage_5_patching.py` | canonical text, forced-prefix errors, pairs, patching, heads, error regimes | E1–E4, gate G2 |
| 6 | `stage_6_confidence.py` | estimators S1–S7 (incl. group-DRO), per-group, LOGO and external evaluation | F1–F3 |
| 7 | `stage_7_explore.py` | exploratory, development CV by default: confident errors, same-confidence AUROC, error types, deletions, logit lens, layer profile, MLP probe, calibration, budgets, speakers | logit-lens self-check |
| – | `compare_runs.py` | one table per research question across all runs → `outputs/reports/comparison/` | – |

Every script takes `--config` (and `--shard`). It writes to a temporary path and renames it on success, so finished shards are
skipped on rerun, and it writes `outputs/reports/stage_N/<run_name>/report.md`, which records the config, git commit, seed,
library versions, data counts, metrics, each acceptance test as pass/fail, and any deviations. Exit codes: `0` means everything
passed, `2` means an acceptance test or blocking gate failed (stop and read the report), and `3` means the projected GPU-hours
exceed the budget line (ask before running).

## Interactive runs on CHPC (recommended for the pilot)

See [chpc/README.md](chpc/README.md). In short: edit `chpc/settings.sh`, then on a GPU node run
`bash chpc/1_setup_env.sh`, `bash chpc/2_check_data.sh` and `bash chpc/3_run_pilot.sh`. The last one runs the
pilot for Whisper small, medium, large-v3 and wav2vec2, plus the extra experiments, and writes a results bundle.

## Quick start on CHPC with batch jobs

```bash
# on a login node
git clone <this repo> ~/asr-error-signals && cd ~/asr-error-signals
vi slurm/env.sh                     # account, partition, GPU type, scratch paths
source slurm/env.sh
bash slurm/setup_chpc.sh            # venv, pinned packages, model prefetch, unit tests

# corpora, unchanged, under $AES_RAW (default /scratch/general/vast/$USER/aes/data/raw)
#   $AES_RAW/l2arctic/...    L2-ARCTIC v5.0 incl. annotation/ TextGrids (any nesting; speaker dirs are found)
#   $AES_RAW/cmu_arctic/...  cmu_us_{bdl,slt,clb,rms}_arctic/ (wav/ + etc/txt.done.data)

sbatch -A $AES_ACCOUNT -p $AES_PARTITION --gres=gpu:$AES_GPU slurm/pilot.sbatch
```

The pilot job runs Stage 0, then the A1 sanity check (Whisper large-v3, decode only), then Stages 1–6 on Whisper small. It
stops at the first failed test or gate. For a diagnostic run that continues past failures and records them, submit with
`KEEP_GOING=1`. To skip A1, use `SKIP_A1=1`.

After the pilot, scale with `bash slurm/submit_scale.sh configs/scale/<config>.yaml`. This submits Stage 1/2 as an array job
with one task per shard, chained to finalize and Stages 3–4 by dependencies. Do not scale until the pilot gates pass and the
human has reviewed `outputs/reports/stage_0/*/counts.csv`.

## Local smoke test (CPU)

```bash
pip install torch -r requirements.lock && export PYTHONPATH=src
export AES_RAW=/path/to/fake/raw AES_MANIFESTS=/tmp/m AES_OUTPUTS=/tmp/o
SKIP_A1=1 KEEP_GOING=1 bash scripts/run_pilot.sh configs/smoke_whisper_base_cpu.yaml
python -m pytest
```

## Other corpora

The L2-ARCTIC and CMU ARCTIC builders are verified against the corpus documentation. CORAAL and EdAcc builders exist, but
their layouts have not been checked against a delivered copy. Sonos, the matched Common Voice subset and Fair-Speech are
read from `data/raw/<corpus>/aes_manifest_input.csv`, which needs the columns `speaker_id, audio_path, ref_text` plus any
metadata (`split` or `official_split`, `dialect_region`, `gender`, `age_band`, `ethnicity`, `is_child`, `slot_spans` as
`a-b;c-d` reference word indices). See [src/aes/data/builders.py](src/aes/data/builders.py).

Qwen2-Audio (optional, step 6) is not implemented.

## Layout

```
chpc/         interactive-node scripts (settings, setup, data check, pilot runner, results bundle)
configs/      pilot (small, medium, large-v3, wav2vec2), A1, smoke and scale configs
scripts/      stage entry points, run_pilot.sh, run_all.sh, make_summary.py
slurm/        env.sh (site settings), setup_chpc.sh, pilot.sbatch, step.sbatch, submit_scale.sh
src/aes/      data/ decode/ align/ acts/ probes/ patching/ confidence/ stats/
tests/        unit and acceptance tests (pytest)
```
