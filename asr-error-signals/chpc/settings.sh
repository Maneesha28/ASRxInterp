# CHPC settings for interactive runs. EDIT THE FIRST BLOCK, then leave the rest.
# Every chpc/*.sh script sources this file. You can also override any value on the command
# line, e.g.  AES_GPU=h100:1 bash chpc/0_request_gpu_node.sh
#
# Find your values with:
#   mychpc batch                                  # your accounts and partitions
#   sinfo -p <partition> -o "%20N %40G %10m"      # GPU types (gres names) and memory per node

# ---------------------------------------------------------------- 1. your allocation (EDIT)
export AES_ACCOUNT=${AES_ACCOUNT:-YOUR-ACCOUNT}        # e.g. <pi>-gpu-np, notchpeak-gpu
export AES_PARTITION=${AES_PARTITION:-YOUR-PARTITION}  # e.g. notchpeak-gpu, granite-gpu
export AES_GPU=${AES_GPU:-h200:1}                      # gres string of the 140 GB GPU; check with sinfo
export AES_CPUS=${AES_CPUS:-16}                        # CPU cores (audio loading and resampling use them)
export AES_MEM=${AES_MEM:-128G}                        # host RAM
export AES_HOURS=${AES_HOURS:-24}                      # interactive session length (partition limits apply)
export AES_PY_MODULE=${AES_PY_MODULE:-python/3.12.12}     # Python >= 3.10 module for the venv: `module spider python`
export AES_ENV=${AES_ENV:-$HOME/software/aes-venv}     # the venv (~6 GB, mostly PyTorch + CUDA libraries)

# ---------------------------------------------------------------- 2. paths
# Code is wherever this repo is checked out. Data and outputs go on scratch (~200 GB for the
# pilot with all layers stored for four models; ~400 GB for the full plan).
# All results, including the bundle from chpc/4_collect_results.sh, stay on scratch. Nothing large
# is written to $HOME. NOTE: /scratch/general/vast purges files not accessed for 60 days, so
# download each bundle to your laptop once it is made.
export AES_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AES_SCRATCH=${AES_SCRATCH:-/scratch/general/vast/$USER/aes}
export AES_KEEP=${AES_KEEP:-$AES_SCRATCH/results}

# ---------------------------------------------------------------- 3. throughput on a 140 GB GPU
# Whisper batch size and data-loader workers. Applied through AES_OVERRIDES to Whisper configs
# only (wav2vec2 must run with batch_size 1). Recorded in every report's config dump.
export AES_WHISPER_BATCH=${AES_WHISPER_BATCH:-64}
export AES_WORKERS=${AES_WORKERS:-12}

# ---------------------------------------------------------------- the rest comes from slurm/env.sh
# (python env location, torch version/index, HF cache, PYTHONPATH, determinism flags, aes_activate)
source "$AES_CODE/slurm/env.sh"
export AES_LOGS=${AES_LOGS:-$AES_OUTPUTS/logs}
export AES_LEDGER=${AES_LEDGER:-$AES_OUTPUTS/run_ledger.tsv}
