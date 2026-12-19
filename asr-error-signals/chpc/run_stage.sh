#!/usr/bin/env bash
# Run chosen stages of one config on the interactive node (same ledger, logging and stop policy
# as chpc/3_run_pilot.sh). Use it to rerun a stage after a fix, or for new configs later
# (for example the Sonos configs in configs/scale/ once the data arrives).
#
#   bash chpc/run_stage.sh configs/pilot_whisper_medium.yaml 3 4 7
#   RERUN=1 bash chpc/run_stage.sh configs/pilot_whisper_small.yaml 7
#   bash chpc/run_stage.sh configs/pilot_whisper_small.yaml 0        # Stage 0 (manifests) only
#
# Stages: 0 1 3 4 5 6 7 7b 8 summary   (1 = prepare + benchmark + decode + finalize; 2 runs inside 1;
#         7b = word-identity and WER-matched controls, reusing Stage 7's cached scores;
#         8 = accent penalty beyond mispronunciation, CPU only;
#         10 = where the penalty appears (pilot configs); 11 = cross-attention intervention (control configs))
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
[ $# -ge 2 ] || { sed -n 2,13p "$0"; exit 1; }
CFG=$1; shift
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
cap_workers
ledger_init
LOG=$AES_LOGS/$(basename "$CFG" .yaml)_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
stages=()
for s in "$@"; do
  if [ "$s" = 0 ]; then
    step "$(run_name_of "$CFG")" stage0 python scripts/stage_0_manifests.py --config "$CFG"
  else
    stages+=("$s")
  fi
done
[ ${#stages[@]} -gt 0 ] && run_config "$CFG" "${stages[*]}"
print_state
echo "Log: $LOG"
