#!/bin/bash
# Pilot (run-order step 1) as one GPU job: Stage 0, A1 (large-v3 decode), Whisper-small Stages 1-6.
# Submit:  source slurm/env.sh && sbatch -A $AES_ACCOUNT -p $AES_PARTITION --gres=gpu:$AES_GPU slurm/pilot.sbatch
# Options (export before sbatch): SKIP_A1=1, KEEP_GOING=1 (diagnostic: continue past failures)
#SBATCH --job-name=aes-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
set -uo pipefail
source "${AES_CODE:-$HOME/asr-error-signals}/slurm/env.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
echo "host=$(hostname) job=$SLURM_JOB_ID gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
bash scripts/run_pilot.sh configs/pilot_whisper_small.yaml configs/a1_whisper_large_v3.yaml
rc=$?
echo "pilot exit code: $rc (0 ok, 2 failed test/gate, 3 over budget)"
exit $rc
