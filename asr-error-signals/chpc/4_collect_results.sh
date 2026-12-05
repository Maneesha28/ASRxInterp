#!/usr/bin/env bash
# Step 4: gather everything needed to interpret the results into one archive you can share.
#
#   bash chpc/4_collect_results.sh            # writes $AES_KEEP/aes_results_<time>.tar.gz
#   INCLUDE_REVIEW=1 bash chpc/4_collect_results.sh   # also the A4/token spot-check files
#
# Included: every stage report (report.md, tables as CSV/parquet, figures), the cross-run
# comparison, layer-sweep tables and layer choices, the run ledger, logs, configs, and an
# environment record (packages, GPU, git commit).
# Excluded: audio, hidden states, per-word tables, patching shards (large, and the plan keeps
# them private). The A4 review and token spot-check files quote corpus transcripts, so they
# are left out unless INCLUDE_REVIEW=1.
set -uo pipefail
source "$(dirname "$0")/settings.sh"
INCLUDE_REVIEW=${INCLUDE_REVIEW:-0}
cd "$AES_CODE"
if [ -z "${CONDA_PREFIX:-}" ]; then aes_activate >/dev/null 2>&1 || true; fi
python scripts/compare_runs.py >/dev/null 2>&1 || echo "note: compare_runs.py failed; bundling without a fresh comparison"

TS=$(date +%Y%m%d_%H%M%S)
NAME=aes_results_$TS
B=$AES_KEEP/$NAME
mkdir -p "$B"/{env,probes,configs}

EXCL=(--exclude '*.tmp' --exclude '*.npy' --exclude '*.npz')
[ "$INCLUDE_REVIEW" = "1" ] || EXCL+=(--exclude 'a4_review_*.md' --exclude 'token_spotcheck.md')
rsync -a "${EXCL[@]}" "$AES_OUTPUTS/reports/" "$B/reports/"
# layer choice and sweep tables live next to the probes
( cd "$AES_OUTPUTS/probes" 2>/dev/null && find . \( -name selection.json -o -name 'layer_sweep*.csv' \) \
    -exec rsync -aR {} "$B/probes/" \; ) || true
find "$AES_OUTPUTS/words" -maxdepth 2 -name 'reference_group_*.json' -exec cp {} "$B/probes/" \; 2>/dev/null
[ -f "$AES_LEDGER" ] && cp "$AES_LEDGER" "$B/run_ledger.tsv"
[ -d "$AES_LOGS" ] && rsync -a "$AES_LOGS/" "$B/logs/"
cp -r configs/. "$B/configs/"

# environment record
{
  echo "date: $(date +%Y-%m-%dT%H:%M:%S%z)"; echo "host: $(hostname)"; echo "job: ${SLURM_JOB_ID:-none}"
  echo "git: $(git rev-parse HEAD 2>/dev/null) dirty=$( [ -n "$(git status --porcelain 2>/dev/null)" ] && echo yes || echo no)"
  echo "AES_WHISPER_BATCH=$AES_WHISPER_BATCH AES_WORKERS=$AES_WORKERS"
} > "$B/env/run_info.txt"
git diff --stat > "$B/env/git_diff_stat.txt" 2>/dev/null || true
pip freeze > "$B/env/pip_freeze.txt" 2>/dev/null || true
nvidia-smi > "$B/env/nvidia_smi.txt" 2>/dev/null || true
du -sh "$AES_OUTPUTS"/* > "$B/env/disk_usage.txt" 2>/dev/null || true

# index for the reader
{
  echo "# Results bundle $NAME"
  echo
  echo "Read in this order:"
  echo "1. \`reports/comparison/comparison.md\`: every run side by side (gates, WER, RQ1-RQ4, Stage 7 headlines)."
  echo "2. \`reports/results_summary_<run>.md\`: one file per run."
  echo "3. \`reports/stage_N/<run>/report.md\`: full stage reports with tests, deviations and tables."
  echo "4. \`run_ledger.tsv\`: every step with exit code (0 ok, 2 test/gate failed, 3 over budget) and seconds."
  echo
  echo "## Runs and steps"
  echo
  if [ -f "$B/run_ledger.tsv" ]; then
    echo '```'
    column -t -s $'\t' "$B/run_ledger.tsv" 2>/dev/null || cat "$B/run_ledger.tsv"
    echo '```'
  fi
  echo
  echo "## Stage reports"
  echo
  (cd "$B/reports" && find . -name report.md | sort | sed 's/^/- /')
} > "$B/README.md"

tar -C "$AES_KEEP" -czf "$AES_KEEP/$NAME.tar.gz" "$NAME"
echo "Results bundle: $AES_KEEP/$NAME.tar.gz ($(du -h "$AES_KEEP/$NAME.tar.gz" | cut -f1))"
echo "Unpacked copy:  $B"
echo "Share the .tar.gz (or the folder) to get the results interpreted."
