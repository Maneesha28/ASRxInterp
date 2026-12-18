#!/usr/bin/env bash
# Step 5: recording-matching control for the accent penalty (Stage 9). Run on the GPU node.
#
#   bash chpc/5_channel_control.sh                      # all four models
#   MODELS="large_v3" bash chpc/5_channel_control.sh     # one model
#
# What it does:
#   1. build    makes a copy of CMU ARCTIC that sounds like L2-ARCTIC's recording setup (CPU, once,
#               about 10-20 minutes). Written to $AES_OUTPUTS/derived_audio/cmu_arctic_l2chan.
#   2. for each model:
#        check    the pilot's L2-ARCTIC word tables must exist (they are reused, not decoded again)
#        decode   decodes only the matched copy (GPU, a few minutes per model; no hidden states)
#        stage8   reruns the accent-penalty test with the matched copy as the native side (CPU)
#        stage9   original vs matched penalty, side by side, with a verdict (CPU)
# Needs the pilot runs of the same models to be finished (their Stage 1 and Stage 8).
# Afterwards: bash chpc/4_collect_results.sh
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
cap_workers
ledger_init
LOG=$AES_LOGS/channel_control_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

MODELS=${MODELS:-"small medium large_v3 wav2vec2"}
cfg_of() { case $1 in wav2vec2) echo configs/control/l2chan_wav2vec2_large.yaml ;;
                      *) echo "configs/control/l2chan_whisper_$1.yaml" ;; esac; }

S9=scripts/stage_9_channel_control.py
step control_l2chan build python $S9 --config configs/control/l2chan_whisper_large_v3.yaml --step build
if [ "$(state_get control_l2chan)" = skipped ]; then
  echo "The matched copy was not built; stopping."; print_state; exit 1
fi

for m in $MODELS; do
  cfg=$(cfg_of "$m")
  run=$(run_name_of "$cfg")
  state_set "$run" ok
  export AES_OVERRIDES
  AES_OVERRIDES=$(overrides_for "$cfg")
  echo "######## run [$run]  config $cfg  overrides $AES_OVERRIDES"
  step "$run" check   python $S9 --config "$cfg" --step check
  [ "$(family_of "$cfg")" = whisper ] && step "$run" prepare python scripts/stage_1_prepare.py --config "$cfg"
  step "$run" decode  python scripts/stage_1_decode.py --config "$cfg" --shard all
  step "$run" stage8  python scripts/stage_8_accent_penalty.py --config "$cfg"
  RERUN=1 step "$run" stage9 python $S9 --config "$cfg" --step compare
  unset AES_OVERRIDES
done
print_state
echo "Log: $LOG"
echo "Verdicts: $AES_OUTPUTS/reports/stage_9/l2chan_*/report.md"
