#!/usr/bin/env bash
# One-time setup: Python environment, pinned packages, model prefetch, tests.
#   cd ~/ASRxInterp/asr-error-signals && bash chpc/1_setup_env.sh      (or: source slurm/env.sh && bash slurm/setup_chpc.sh)
# Default is a plain venv on a CHPC Python module (AES_ENV_KIND=venv); AES_ENV_KIND=conda builds a conda env instead.
# Optional: export HF_TOKEN=... first (the models are public; a token avoids rate limits).
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$AES_RAW" "$AES_MANIFESTS" "$AES_OUTPUTS" "$HF_HOME" "$(dirname "$AES_ENV")"
module purge >/dev/null 2>&1 || true
module load "$AES_PY_MODULE" || { echo "module '$AES_PY_MODULE' not found; pick one with 'module spider python' and set AES_PY_MODULE in chpc/settings.sh"; exit 1; }
if [ "$AES_ENV_KIND" = conda ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  [ -d "$AES_ENV" ] || conda create -y -p "$AES_ENV" python=3.11
  conda activate "$AES_ENV"
else
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
    echo "$(python3 --version) from module '$AES_PY_MODULE' is too old; need Python >= 3.10 (see 'module spider python')"; exit 1; }
  echo "base python: $(command -v python3) ($(python3 --version))"
  [ -f "$AES_ENV/bin/activate" ] || python3 -m venv "$AES_ENV"
  source "$AES_ENV/bin/activate"
fi
pip install --upgrade pip
pip install "torch==$AES_TORCH_VERSION" --index-url "$AES_TORCH_INDEX"
pip install -r "$AES_CODE/requirements.lock"
pip install -e "$AES_CODE" --no-deps
pip freeze > "$AES_OUTPUTS/pip_freeze_$(date +%Y%m%d).txt"
du -sh "$AES_ENV" | sed 's/^/environment size: /'
python "$AES_CODE/scripts/prefetch_models.py" "$AES_CODE"/configs/*.yaml "$AES_CODE"/configs/scale/*.yaml
HF_HUB_OFFLINE=1 AES_TEST_MODEL=openai/whisper-small python -m pytest -q -p no:cacheprovider "$AES_CODE/tests"
echo "Setup done. Corpora go under $AES_RAW/<corpus>/ (l2arctic, cmu_arctic, ...)."
