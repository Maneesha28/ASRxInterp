#!/usr/bin/env bash
# One-time setup on a CHPC login node: environment, pinned packages, model prefetch, tests.
#   cd ~/asr-error-signals && source slurm/env.sh && bash slurm/setup_chpc.sh
# Optional: export HF_TOKEN=... first (the models are public; a token avoids rate limits).
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$AES_RAW" "$AES_MANIFESTS" "$AES_OUTPUTS" "$HF_HOME" "$(dirname "$AES_ENV")"
module purge >/dev/null 2>&1 || true
module load "$AES_PY_MODULE"
source "$(conda info --base)/etc/profile.d/conda.sh"
if [ ! -d "$AES_ENV" ]; then
  conda create -y -p "$AES_ENV" python=3.11
fi
conda activate "$AES_ENV"
pip install --upgrade pip
pip install "torch==$AES_TORCH_VERSION" --index-url "$AES_TORCH_INDEX"
pip install -r "$AES_CODE/requirements.lock"
pip install -e "$AES_CODE" --no-deps
pip freeze > "$AES_OUTPUTS/pip_freeze_$(date +%Y%m%d).txt"
python "$AES_CODE/scripts/prefetch_models.py" "$AES_CODE"/configs/*.yaml "$AES_CODE"/configs/scale/*.yaml
HF_HUB_OFFLINE=1 AES_TEST_MODEL=openai/whisper-small python -m pytest -q "$AES_CODE/tests"
echo "Setup done. Corpora go under $AES_RAW/<corpus>/ (l2arctic, cmu_arctic, ...)."
