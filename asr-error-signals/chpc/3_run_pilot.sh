#!/usr/bin/env bash
# Step 3: every pilot experiment on L2-ARCTIC + CMU ARCTIC, run on an interactive GPU node.
#
#   bash chpc/3_run_pilot.sh                    # everything (about 12-20 GPU-hours on one large GPU)
#   MODELS="small" bash chpc/3_run_pilot.sh     # only the gated pilot (Whisper small; ~2-3 hours)
#
# What runs, in order:
#   1. Stage 0: manifests and speaker splits (shared by all runs)
#   2. A1: Whisper large-v3 decode-only error-rate sanity check (the plan's first test)
#   3. For each model in MODELS: Stages 1-7 and a per-run summary
#        small     the plan's pilot (gates G1, G2)               configs/pilot_whisper_small.yaml
#        medium    same data, bigger model                      configs/pilot_whisper_medium.yaml
#        large_v3  same data, the plan's primary model          configs/pilot_whisper_large_v3.yaml
#        wav2vec2  a CTC model (Stages 1-4 and 7)               configs/pilot_wav2vec2_large.yaml
#   4. Extra experiments:
#        - full patching (all error instances, dev + confirmation pairs) for FULL_PATCH_MODELS,
#          capped at FULL_PATCH_MAX_INSTANCES error instances; the pilot G2 run uses only 200 pairs
#        - CONFIRM_EXPLORE=1: Stage 7 once more, fitted on development and scored on confirmation
#          speakers (do this once, after you have decided what to look at)
#   5. Cross-run comparison and the results bundle for sharing (chpc/4_collect_results.sh)
#
# Options (environment variables):
#   MODELS="small medium large_v3 wav2vec2"   which pilot runs, in order
#   SKIP_A1=1                                 skip the large-v3 sanity check
#   STRICT=1                                  stop at the first failed test or gate (ground rule 6).
#                                             Default 0: keep going, mark the run not gate-valid
#   RERUN=1                                   redo steps the ledger marks as done
#   FRESH=1                                   start from zero: rename old outputs and manifests, rebuild
#   FULL_PATCH_MODELS="small"                 models for the full patching run ("" to skip)
#   FULL_PATCH_MAX_INSTANCES=3000
#   CONFIRM_EXPLORE=0
#
# A step that the ledger shows as finished is skipped, so after a dropped session just run the
# same command again. Everything prints to the screen and to $AES_LOGS/pilot_<time>.log.
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
MODELS=${MODELS:-"small medium large_v3 wav2vec2"}
SKIP_A1=${SKIP_A1:-0}
FULL_PATCH_MODELS=${FULL_PATCH_MODELS-small}
FULL_PATCH_MAX_INSTANCES=${FULL_PATCH_MAX_INSTANCES:-3000}
CONFIRM_EXPLORE=${CONFIRM_EXPLORE:-0}

aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
FRESH=${FRESH:-0}

# ---------------------------------------------------------------- 0. preflight (no GPU time spent)
# Stops here if a model's weights are missing from the cache, if any audio or annotation file in
# the manifests is gone from disk, or if the shell has no GPU. See scripts/preflight.py.
cfg_of_early() { case $1 in small) echo configs/pilot_whisper_small.yaml ;; medium) echo configs/pilot_whisper_medium.yaml ;;
  large_v3) echo configs/pilot_whisper_large_v3.yaml ;; wav2vec2) echo configs/pilot_wav2vec2_large.yaml ;; esac; }
need_models=""
for m in $MODELS; do c=$(cfg_of_early "$m"); [ -n "$c" ] && need_models="$need_models $(model_of "$c")"; done
[ "$SKIP_A1" != "1" ] && need_models="$need_models $(model_of configs/a1_whisper_large_v3.yaml)"
python scripts/preflight.py --models $(echo $need_models | tr ' ' '\n' | sort -u) || exit 1
cap_workers

# FRESH=1: start everything from zero. The old outputs and manifests are renamed, not deleted,
# so nothing is lost; delete the *_old_<time> folders yourself once the new run looks right.
STAGE0_ARGS=""
if [ "$FRESH" = "1" ]; then
  stamp=$(date +%Y%m%d_%H%M%S)
  [ -d "$AES_OUTPUTS" ] && mv "$AES_OUTPUTS" "${AES_OUTPUTS}_old_$stamp" && echo "FRESH=1: moved old outputs to ${AES_OUTPUTS}_old_$stamp"
  [ -d "$AES_MANIFESTS" ] && mv "$AES_MANIFESTS" "${AES_MANIFESTS}_old_$stamp" && echo "FRESH=1: moved old manifests to ${AES_MANIFESTS}_old_$stamp"
  STAGE0_ARGS="--rebuild"
fi
ledger_init
LOG=$AES_LOGS/pilot_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "################ pilot experiments  $(date +%Y-%m-%dT%H:%M:%S%z)"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  code $AES_CODE  git $(git -C "$AES_CODE" rev-parse --short HEAD 2>/dev/null)"
echo "outputs $AES_OUTPUTS  log $LOG"
echo "MODELS='$MODELS' STRICT=$STRICT RERUN=$RERUN SKIP_A1=$SKIP_A1 FULL_PATCH_MODELS='$FULL_PATCH_MODELS' CONFIRM_EXPLORE=$CONFIRM_EXPLORE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "WARNING: no GPU visible"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || [ "${AES_ALLOW_CPU:-0}" = 1 ] || {
  echo "No CUDA GPU in this shell. Get a GPU node first: bash chpc/0_request_gpu_node.sh"; exit 1; }

cfg_of() {
  case $1 in
    small) echo configs/pilot_whisper_small.yaml ;;
    medium) echo configs/pilot_whisper_medium.yaml ;;
    large_v3) echo configs/pilot_whisper_large_v3.yaml ;;
    wav2vec2) echo configs/pilot_wav2vec2_large.yaml ;;
    *) echo "unknown model '$1'" >&2; return 1 ;;
  esac
}

# ---------------------------------------------------------------- 1. data
step pilot_data stage0 python scripts/stage_0_manifests.py --config configs/pilot_whisper_small.yaml $STAGE0_ARGS
if [ ! -f "$AES_MANIFESTS/l2arctic.parquet" ] || [ ! -f "$AES_MANIFESTS/cmu_arctic.parquet" ]; then
  echo "Manifests missing; nothing else can run. Fix the data (bash chpc/2_check_data.sh)."; exit 1
fi
if [ "$FRESH" = "1" ]; then   # the rebuilt manifests list what is on disk now; check it once more
  python scripts/preflight.py || exit 1
fi
echo "Review the count table: $AES_OUTPUTS/reports/stage_0/pilot_whisper_small/counts.csv"

# ---------------------------------------------------------------- 2. A1 sanity check
if [ "$SKIP_A1" != "1" ]; then
  A1=configs/a1_whisper_large_v3.yaml
  AES_OVERRIDES=$(overrides_for "$A1"); export AES_OVERRIDES
  state_set a1_whisper_large_v3 ok
  step a1_whisper_large_v3 benchmark python scripts/stage_1_decode.py   --config "$A1" --benchmark 500
  step a1_whisper_large_v3 decode    python scripts/stage_1_decode.py   --config "$A1" --shard all
  step a1_whisper_large_v3 finalize  python scripts/stage_1_finalize.py --config "$A1"
  unset AES_OVERRIDES
fi

# ---------------------------------------------------------------- 3. per-model pilot runs
for m in $MODELS; do
  cfg=$(cfg_of "$m") || continue
  run_config "$cfg" "1 3 4 5 6 7 7b 8 summary"
done

# ---------------------------------------------------------------- 4. extra experiments
for m in $FULL_PATCH_MODELS; do
  cfg=$(cfg_of "$m") || continue
  base=$(run_name_of "$cfg")
  [ "$(family_of "$cfg")" = whisper ] || continue
  if [ "$(state_get "$base")" = "skipped" ] || ! step_finished "$base" stage3; then
    echo "--- full patching for $m: skipped (its Stage 3 did not finish)"; continue
  fi
  export AES_OVERRIDES="{batch_size: $AES_WHISPER_BATCH, num_workers: $AES_WORKERS, run_name: ${base}_patchfull, patching: {subset: full, max_instances: $FULL_PATCH_MAX_INSTANCES}}"
  state_set "${base}_patchfull" ok
  step "${base}_patchfull" stage5 python scripts/stage_5_patching.py --config "$cfg" --step all
  unset AES_OVERRIDES
done
if [ "$CONFIRM_EXPLORE" = "1" ]; then
  for m in $MODELS; do
    cfg=$(cfg_of "$m") || continue
    base=$(run_name_of "$cfg")
    step_finished "$base" stage3 || continue
    o=$(overrides_for "$cfg")
    export AES_OVERRIDES="${o%\}}, run_name: ${base}_explore_confirm, explore: {eval: confirmation}}"
    state_set "${base}_explore_confirm" ok
    step "${base}_explore_confirm" stage7 python scripts/stage_7_explore.py --config "$cfg"
    step "${base}_explore_confirm" stage7b python scripts/stage_7_explore.py --config "$cfg" --report-stage 7b
    unset AES_OVERRIDES
  done
fi

# ---------------------------------------------------------------- 5. compare and bundle
RERUN=1 step pilot_all compare python scripts/compare_runs.py
print_state
echo "Log: $LOG"
bash "$AES_CODE/chpc/4_collect_results.sh"
