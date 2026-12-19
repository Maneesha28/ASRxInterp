#!/usr/bin/env bash
# Step 6: where does the accent penalty arise (Stage 10), and does strengthening the decoder's use of
# the audio shrink it (Stage 11)? Whisper models only. Run on the GPU node, after steps 3 and 5.
#
#   bash chpc/6_where_and_fix.sh                       # small, medium, large-v3
#   MODELS="large_v3" bash chpc/6_where_and_fix.sh
#   CONDITIONS="base late:1.2 late:1.5" bash chpc/6_where_and_fix.sh   # fewer Stage 11 conditions
#
#   stage10  logit lens on the hidden states the pilot saved (pilot configs; minutes per model)
#   stage11  decodes the annotated L2-ARCTIC utterances and the matching native recordings once per
#            condition, with decoder cross-attention scaled (control configs; native side = the
#            recording-matched copy from step 5). Default: base, late x {0.8, 1.2, 1.5},
#            all x {0.8, 1.2, 1.5}. About 25 minutes (small) to 1.5 hours (large-v3) per model.
#            Finished conditions are kept, so a stopped run can simply be restarted.
# Afterwards: bash chpc/4_collect_results.sh
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
cap_workers
ledger_init
LOG=$AES_LOGS/where_and_fix_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

MODELS=${MODELS:-"small medium large_v3"}
COND_ARGS=()
[ -n "${CONDITIONS:-}" ] && COND_ARGS=(--conditions $CONDITIONS)
for m in $MODELS; do
  pilot=configs/pilot_whisper_$m.yaml
  ctl=configs/control/l2chan_whisper_$m.yaml
  export AES_OVERRIDES
  AES_OVERRIDES=$(overrides_for "$pilot")
  state_set "$(run_name_of "$pilot")" ok
  state_set "$(run_name_of "$ctl")" ok
  step "$(run_name_of "$pilot")" stage10 python scripts/stage_10_where.py --config "$pilot"
  step "$(run_name_of "$ctl")"   stage11 python scripts/stage_11_intervene.py --config "$ctl" "${COND_ARGS[@]}"
  unset AES_OVERRIDES
done
print_state
echo "Log: $LOG"
echo "Reports: $AES_OUTPUTS/reports/stage_10/pilot_whisper_*/ and stage_11/l2chan_whisper_*/"
