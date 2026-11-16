#!/bin/bash
# Generic single step: sbatch [...] slurm/step.sbatch <script.py> <config> [extra args]
# With an array job, --shard is set to $SLURM_ARRAY_TASK_ID.
#SBATCH --job-name=aes-step
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
source "${AES_CODE:-$HOME/asr-error-signals}/slurm/env.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
SCRIPT=$1; CFG=$2; shift 2
EXTRA=("$@")
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then EXTRA+=(--shard "$SLURM_ARRAY_TASK_ID"); fi
echo "host=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID:-none}: python scripts/$SCRIPT --config $CFG ${EXTRA[*]}"
python "scripts/$SCRIPT" --config "$CFG" "${EXTRA[@]}"
