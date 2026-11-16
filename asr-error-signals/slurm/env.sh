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
export HF_HOME=${HF_HOME:-$AES_SCRATCH/hf_cache}
export AES_ENV=${AES_ENV:-$HOME/software/aes-env}          # python environment (not on scratch: purge)

# --- Python / torch
export AES_PY_MODULE=${AES_PY_MODULE:-miniforge3}           # `module spider miniforge3` to confirm
export AES_TORCH_VERSION=${AES_TORCH_VERSION:-2.15.0}
export AES_TORCH_INDEX=${AES_TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

# --- Determinism / runtime
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH=$AES_CODE/src:${PYTHONPATH:-}

aes_activate() {
  module purge >/dev/null 2>&1 || true
  module load "$AES_PY_MODULE"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$AES_ENV"
}
