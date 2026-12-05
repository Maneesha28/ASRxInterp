#!/usr/bin/env bash
# Step 1 (once): Python environment, pinned packages, model downloads, unit tests.
# Run on a login node or the GPU node (both have internet on CHPC). Takes 10-20 minutes.
# Optional: export HF_TOKEN=... first (the models are public; a token avoids rate limits).
set -euo pipefail
source "$(dirname "$0")/settings.sh"
echo "code:    $AES_CODE"
echo "env:     $AES_ENV"
echo "scratch: $AES_SCRATCH"
mkdir -p "$AES_KEEP"
bash "$AES_CODE/slurm/setup_chpc.sh"
echo
echo "Next: put the corpora under $AES_RAW (see chpc/README.md), then run"
echo "  bash chpc/2_check_data.sh"
