#!/usr/bin/env bash
# Step 7: cross-splicing (Stage 12). Is the accent penalty in the word, or in its context?
# Run on the GPU node, after step 5 (it needs the recording-matched native copy).
#
#   bash chpc/7_splice.sh                         # all four models
#   MODELS="large_v3 wav2vec2" bash chpc/7_splice.sh
#   ACCEPT_ALIGN=1 bash chpc/7_splice.sh          # decode even if the alignment check failed
#
#   align    word times for every recording (wav2vec2 forced alignment, checked against the
#            L2-ARCTIC annotators' times); once, about 15-30 minutes
#   build    16,000 spliced recordings and their manifest; once, CPU, about 10-20 minutes
#   per model: decode the spliced recordings (no hidden states), then analyze (CPU)
#            about 10 minutes (small) to 40 minutes (large-v3, wav2vec2) per model
# Afterwards: bash chpc/4_collect_results.sh
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
cap_workers
ledger_init
LOG=$AES_LOGS/splice_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

MODELS=${MODELS:-"small medium large_v3 wav2vec2"}
cfg_of() { case $1 in wav2vec2) echo configs/splice/splice_wav2vec2_large.yaml ;;
                      *) echo "configs/splice/splice_whisper_$1.yaml" ;; esac; }
S12=scripts/stage_12_splice.py
BASE=configs/splice/splice_whisper_large_v3.yaml
state_set splice_build ok
step splice_build align python $S12 --config $BASE --step align
step splice_build build python $S12 --config $BASE --step build
if [ "$(state_get splice_build)" != ok ]; then
  if [ "${ACCEPT_ALIGN:-0}" = 1 ]; then
    echo "Alignment or build did not pass, but ACCEPT_ALIGN=1: decoding anyway. The splice-cost rows of the"
    echo "Stage 12 report (spliced vs unspliced) show whether the word boundaries were good enough."
  else
    echo "Alignment or build did not pass; read reports/stage_12_align and stage_12_build first."
    echo "To decode anyway and judge the splices from the splice cost: ACCEPT_ALIGN=1 bash chpc/7_splice.sh"
    print_state; exit 1
  fi
fi
for m in $MODELS; do
  cfg=$(cfg_of "$m")
  run=$(run_name_of "$cfg")
  state_set "$run" ok
  export AES_OVERRIDES
  AES_OVERRIDES=$(overrides_for "$cfg")
  step "$run" decode  python scripts/stage_1_decode.py --config "$cfg" --shard all
  RERUN=1 step "$run" stage12 python $S12 --config "$cfg" --step analyze
  unset AES_OVERRIDES
done
print_state
echo "Log: $LOG"
echo "Verdicts: $AES_OUTPUTS/reports/stage_12/splice_*/report.md"
