# Site settings for CHPC (University of Utah). EDIT THESE, then `source slurm/env.sh`.
# Check your accounts/partitions with `mychpc batch` (or `sacctmgr show assoc user=$USER`)
# and GPU types with `sinfo -p notchpeak-gpu -o "%N %G"`.

# --- SLURM
export AES_ACCOUNT=${AES_ACCOUNT:-notchpeak-gpu}       # e.g. <your-pi>-gpu, notchpeak-gpu, or owner-gpu-guest
export AES_PARTITION=${AES_PARTITION:-notchpeak-gpu}   # e.g. notchpeak-gpu, granite-gpu, notchpeak-gpu-guest (preemptable)
export AES_GPU=${AES_GPU:-a100:1}                      # gres string: a100:1, h100:1, l40s:1, a6000:1 ...
export AES_CPU_PARTITION=${AES_CPU_PARTITION:-notchpeak}  # for CPU-only steps (optional)
export AES_CPU_ACCOUNT=${AES_CPU_ACCOUNT:-$AES_ACCOUNT}

# --- Paths. Code in your home or group space; data and outputs on scratch (~400 GB needed).
# NOTE: /scratch/general/vast purges files not accessed for 60 days. Copy reports elsewhere.
export AES_CODE=${AES_CODE:-$HOME/asr-error-signals}
export AES_SCRATCH=${AES_SCRATCH:-/scratch/general/vast/$USER/aes}
export AES_RAW=${AES_RAW:-$AES_SCRATCH/data/raw}           # put corpora here, unchanged (read-only)
export AES_MANIFESTS=${AES_MANIFESTS:-$AES_SCRATCH/data/manifests}
export AES_OUTPUTS=${AES_OUTPUTS:-$AES_SCRATCH/outputs}
# All downloaded models and caches live on scratch, never in $HOME. These are set unconditionally,
# so an HF_HOME from ~/.bashrc cannot send models to the home folder.
export HF_HOME="/scratch/general/vast/${USER}/huggingface"   # shared Hugging Face hub for all projects
export HF_HUB_CACHE="${HF_HOME}/hub"
export XDG_CACHE_HOME=$AES_SCRATCH/cache                     # generic ~/.cache users
export TORCH_HOME=$AES_SCRATCH/cache/torch
export MPLCONFIGDIR=$AES_SCRATCH/cache/matplotlib
export PIP_CACHE_DIR=$AES_SCRATCH/cache/pip
export TRITON_CACHE_DIR=$AES_SCRATCH/cache/triton                # GPU kernel caches (were ~/.triton, ~/.nv)
export CUDA_CACHE_PATH=$AES_SCRATCH/cache/nv
export AES_ENV=${AES_ENV:-$HOME/software/aes-venv}         # python environment (not on scratch: purge)

# --- Python / torch
# Default: a plain venv built on a CHPC Python module (no conda). The venv points at that
# module's interpreter, so the same module is loaded every time the venv is activated.
# Pick a Python >= 3.10 module with `module spider python` and set it here.
# AES_ENV_KIND=conda keeps the old behaviour (conda env from the miniforge3 module).
export AES_ENV_KIND=${AES_ENV_KIND:-venv}
if [ "$AES_ENV_KIND" = conda ]; then
  export AES_PY_MODULE=${AES_PY_MODULE:-miniforge3}
else
  export AES_PY_MODULE=${AES_PY_MODULE:-python/3.11}
fi
export PIP_NO_CACHE_DIR=1                                   # no pip download cache filling $HOME
export AES_TORCH_VERSION=${AES_TORCH_VERSION:-2.11.0}
export AES_TORCH_INDEX=${AES_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

# --- Determinism / runtime
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$AES_CODE/src:${PYTHONPATH:-}

aes_activate() {
  module purge >/dev/null 2>&1 || true
  module load "$AES_PY_MODULE"
  if [ "$AES_ENV_KIND" = conda ]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$AES_ENV"
  else
    [ -f "$AES_ENV/bin/activate" ] || { echo "no venv at $AES_ENV: run chpc/1_setup_env.sh" >&2; return 1; }
    # shellcheck disable=SC1091
    source "$AES_ENV/bin/activate"
  fi
}
