# Shared helpers for the chpc/*.sh scripts. Source after settings.sh.
#
# step <run_name> <step_name> <command...>
#   Runs one pipeline step, appends a line to the run ledger ($AES_LEDGER, tab-separated:
#   time, run, step, exit code, seconds, host, slurm job) and applies the stop policy:
#     exit 0  ok
#     exit 2  an acceptance test or gate failed -> with STRICT=1 stop everything; otherwise
#             mark the run "not gate-valid" and continue (the ledger and reports keep the record)
#     exit 3  projected GPU-hours above the budget line -> skip the rest of THIS run (ground
#             rule 8: ask before running it), continue with the next run
#     other   crash -> skip the rest of this run, continue with the next run
#   A step already recorded with exit 0 (or exit 2 when STRICT=0) is skipped unless RERUN=1 (so a killed session can
#   simply be restarted). Decoding is resumable at shard level regardless.

STRICT=${STRICT:-0}
RERUN=${RERUN:-0}
# Run states (ok | not-gate-valid | skipped), kept in plain variables so bash 3.2 works too.
RUN_NAMES=""
_svar() { printf 'RUNSTATE_%s' "$(printf '%s' "$1" | tr -c 'A-Za-z0-9_' '_')"; }
state_get() { local v; v=$(_svar "$1"); eval "printf '%s' \"\${$v:-}\""; }
state_set() {
  local v; v=$(_svar "$1"); eval "$v=\$2"
  case " $RUN_NAMES " in *" $1 "*) ;; *) RUN_NAMES="$RUN_NAMES $1" ;; esac
}

ledger_init() {
  mkdir -p "$(dirname "$AES_LEDGER")" "$AES_LOGS"
  [ -f "$AES_LEDGER" ] || printf 'time\trun\tstep\trc\tseconds\thost\tjob\n' > "$AES_LEDGER"
}

step_done() {  # step_done <run> <step> -> 0 if a successful ledger line exists
  awk -F'\t' -v r="$1" -v s="$2" '$2==r && $3==s && $4==0 {f=1} END {exit !f}' "$AES_LEDGER" 2>/dev/null
}

step_finished() {  # like step_done, but also accepts exit 2 (finished; a test or gate failed)
  awk -F'\t' -v r="$1" -v s="$2" '$2==r && $3==s && ($4==0 || $4==2) {f=1} END {exit !f}' "$AES_LEDGER" 2>/dev/null
}

overrides_for() {  # AES_OVERRIDES for a config: batch size for Whisper, workers for all
  local cfg=$1
  if grep -q "^model: .*whisper" "$cfg"; then
    echo "{batch_size: $AES_WHISPER_BATCH, num_workers: $AES_WORKERS}"
  else
    echo "{num_workers: $AES_WORKERS}"
  fi
}

step() {
  local run=$1 name=$2; shift 2
  if [ "$(state_get "$run")" = "skipped" ]; then
    echo "--- [$run] $name: skipped (an earlier step of this run stopped it)"
    return 0
  fi
  if [ "$RERUN" != "1" ] && step_done "$run" "$name"; then
    echo "--- [$run] $name: already done (ledger); set RERUN=1 to redo"
    return 0
  fi
  if [ "$RERUN" != "1" ] && [ "$STRICT" != "1" ] && step_finished "$run" "$name"; then
    # finished earlier with a failed test (exit 2); rerunning gives the same result
    echo "--- [$run] $name: already done with a failed test (ledger); set RERUN=1 to redo"
    state_set "$run" not-gate-valid
    return 0
  fi
  echo "=================== [$run] $name  ($(date +%Y-%m-%dT%H:%M:%S%z))"
  echo "+ $*"
  local t0=$SECONDS rc
  "$@"
  rc=$?
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" "$run" "$name" "$rc" "$((SECONDS - t0))" \
    "$(hostname -s)" "${SLURM_JOB_ID:-none}" >> "$AES_LEDGER"
  case $rc in
    0) ;;
    2) echo "!!! [$run] $name: a test or gate FAILED (exit 2). Read its report.md."
       if [ "$STRICT" = "1" ]; then echo "STRICT=1: stopping (ground rule 6)."; exit 2; fi
       state_set "$run" not-gate-valid
       echo "    Continuing (STRICT=0). Later results of [$run] are diagnostic, not gate-valid." ;;
    3) echo "!!! [$run] $name: projected GPU-hours exceed the budget line (exit 3). Ground rule 8:"
       echo "    the rest of [$run] is skipped. Raise budget.stage12_gpu_hours in its config if you approve."
       state_set "$run" skipped ;;
    *) echo "!!! [$run] $name: crashed (exit $rc). The rest of [$run] is skipped; see the log above."
       state_set "$run" skipped ;;
  esac
  return 0
}

run_name_of() { grep -m1 "^run_name:" "$1" | awk '{print $2}'; }
model_of() { grep -m1 "^model:" "$1" | awk '{print $2}'; }

# Lower AES_WORKERS to fit the CPUs this shell may use (one is kept for the main process).
# The 5 December run had 2 CPUs but asked for 12 data-loader workers.
cap_workers() {
  local n
  n=$(python -c "import os; print(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())")
  if [ "$AES_WORKERS" -gt $((n - 1)) ]; then
    local w=$((n - 1)); [ "$w" -lt 1 ] && w=1
    echo "CPUs available: $n. Lowering data-loader workers from $AES_WORKERS to $w."
    export AES_WORKERS=$w
  fi
}
family_of() { if grep -q "^model: .*whisper" "$1"; then echo whisper; else echo ctc; fi; }

# Stages 1-7 (+ summary) for one config. Stage 5 (patching) and Stage 6 (DRO confidence) only
# for Whisper, matching the plan (wav2vec2 runs Stages 1-4; Stage 7 is extra).
run_config() {
  local cfg=$1 stages=${2:-"1 3 4 5 6 7 7b 8 summary"}
  local run fam
  run=$(run_name_of "$cfg")
  fam=$(family_of "$cfg")
  [ -n "$(state_get "$run")" ] || state_set "$run" ok
  export AES_OVERRIDES
  AES_OVERRIDES=$(overrides_for "$cfg")
  echo "######## run [$run]  config $cfg  family $fam  overrides $AES_OVERRIDES  stages: $stages"
  for s in $stages; do
    case $s in
      1) step "$run" prepare   python scripts/stage_1_prepare.py  --config "$cfg"
         step "$run" benchmark python scripts/stage_1_decode.py   --config "$cfg" --benchmark 500
         step "$run" decode    python scripts/stage_1_decode.py   --config "$cfg" --shard all
         step "$run" finalize  python scripts/stage_1_finalize.py --config "$cfg" ;;
      3) step "$run" stage3    python scripts/stage_3_probes.py   --config "$cfg" ;;
      4) step "$run" stage4    python scripts/stage_4_transfer.py --config "$cfg" ;;
      5) [ "$fam" = whisper ] && step "$run" stage5 python scripts/stage_5_patching.py --config "$cfg" --step all ;;
      6) [ "$fam" = whisper ] && step "$run" stage6 python scripts/stage_6_confidence.py --config "$cfg" ;;
      7) step "$run" stage7    python scripts/stage_7_explore.py  --config "$cfg" ;;
      7b) step "$run" stage7b  python scripts/stage_7_explore.py  --config "$cfg" --report-stage 7b ;;
      8) step "$run" stage8    python scripts/stage_8_accent_penalty.py --config "$cfg" ;;   # CPU only
      10) [ "$fam" = whisper ] && step "$run" stage10 python scripts/stage_10_where.py --config "$cfg" ;;
      11) [ "$fam" = whisper ] && step "$run" stage11 python scripts/stage_11_intervene.py --config "$cfg" ;;
      summary) RERUN=1 step "$run" summary python scripts/make_summary.py --config "$cfg" ;;   # cheap; always refresh
      *) echo "unknown stage '$s' (use 1 3 4 5 6 7 7b 8 10 11 summary)"; return 1 ;;
    esac
  done
  unset AES_OVERRIDES
}

print_state() {
  echo "################ run states"
  for r in $RUN_NAMES; do echo "  $r: $(state_get "$r")"; done
  echo "Ledger: $AES_LEDGER"
}
