#!/usr/bin/env bash
# Pilot (run-order step 1): Stage 0, A1 on large-v3, then Stages 1-6 on Whisper small with
# L2-ARCTIC + CMU ARCTIC. Stops at the first failed acceptance test or gate (ground rule 6)
# unless KEEP_GOING=1, which continues for diagnosis and marks the run as such in the log.
#
# Usage: bash scripts/run_pilot.sh [configs/pilot_whisper_small.yaml] [configs/a1_whisper_large_v3.yaml]
set -uo pipefail
CFG=${1:-configs/pilot_whisper_small.yaml}
A1CFG=${2:-configs/a1_whisper_large_v3.yaml}
SKIP_A1=${SKIP_A1:-0}
KEEP_GOING=${KEEP_GOING:-0}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
FAILED=()

run() {  # run <label> <cmd...>
  local label=$1; shift
  echo "=================== $label: $* ($(date -Is))"
  "$@"
  local rc=$?
  if [ $rc -eq 3 ]; then
    echo "!!! $label: projected GPU-hours exceed the budget line (ground rule 8). Ask the human; stopping."
    exit 3
  elif [ $rc -ne 0 ]; then
    FAILED+=("$label(rc=$rc)")
    if [ "$KEEP_GOING" = "1" ]; then
      echo "!!! $label failed (rc=$rc); KEEP_GOING=1 so continuing for diagnosis. Results after this point are NOT gate-valid."
    else
      echo "!!! $label failed (rc=$rc). Stop and read its report under outputs/reports/ (ground rule 6)."
      exit $rc
    fi
  fi
}

run "stage0"            python scripts/stage_0_manifests.py --config "$CFG"
if [ "$SKIP_A1" != "1" ]; then
  run "A1 benchmark"    python scripts/stage_1_decode.py --config "$A1CFG" --benchmark 500
  run "A1 decode"       python scripts/stage_1_decode.py --config "$A1CFG" --shard all
  run "A1 finalize"     python scripts/stage_1_finalize.py --config "$A1CFG"
fi
run "stage1 prepare"    python scripts/stage_1_prepare.py --config "$CFG"
run "stage1 benchmark"  python scripts/stage_1_decode.py --config "$CFG" --benchmark 500
run "stage1+2 decode"   python scripts/stage_1_decode.py --config "$CFG" --shard all
run "stage1+2 checks"   python scripts/stage_1_finalize.py --config "$CFG"
run "stage3 probes"     python scripts/stage_3_probes.py --config "$CFG"
run "stage4 transfer"   python scripts/stage_4_transfer.py --config "$CFG"
run "stage5 patching"   python scripts/stage_5_patching.py --config "$CFG" --step all
run "stage6 confidence" python scripts/stage_6_confidence.py --config "$CFG"
run "summary"           python scripts/make_summary.py --config "$CFG"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Pilot finished with failures: ${FAILED[*]}"
  exit 2
fi
echo "Pilot finished: all tests and blocking gates passed. Read outputs/reports/*/$(basename "$CFG" .yaml)/report.md"
