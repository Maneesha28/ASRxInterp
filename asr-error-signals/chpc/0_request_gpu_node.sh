#!/usr/bin/env bash
# Step 0: get an interactive GPU node. Run this on a LOGIN node, inside tmux, so that a dropped
# SSH connection does not kill the session:
#
#   tmux new -s aes                      # (later: tmux attach -t aes)
#   bash chpc/0_request_gpu_node.sh      # you land in a shell on the GPU node
#   bash chpc/3_run_pilot.sh             # then run the experiments there
#
# Values come from chpc/settings.sh (account, partition, GPU, CPUs, memory, hours).
set -euo pipefail
source "$(dirname "$0")/settings.sh"
if [[ "$AES_ACCOUNT" == YOUR-* || "$AES_PARTITION" == YOUR-* ]]; then
  echo "Edit AES_ACCOUNT and AES_PARTITION in chpc/settings.sh first (see 'mychpc batch')." >&2
  exit 1
fi
# srun --pty (not salloc): with salloc, newer Slurm versions start the shell as a job step that
# does not inherit --cpus-per-task, so the shell saw only 2 CPUs although 16 were allocated.
cmd=(srun -A "$AES_ACCOUNT" -p "$AES_PARTITION" --gres=gpu:"$AES_GPU" -N 1 -n 1
     -c "$AES_CPUS" --mem="$AES_MEM" -t "$AES_HOURS:00:00" -J aes-interactive --pty bash -l)
echo "+ ${cmd[*]}"
exec "${cmd[@]}"
