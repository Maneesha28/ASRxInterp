#!/usr/bin/env bash
# Submit Stages 1-6 for one scale config as a dependency chain of SLURM jobs.
# Shards of Stage 1/2 and Stage 5 patching run as array jobs (extra GPUs cut wall time).
#   source slurm/env.sh && bash slurm/submit_scale.sh configs/scale/whisper_large_v3_main.yaml [--through 2|3|4|5]
# The benchmark job must succeed (exit 0) before decoding starts; exit 3 = over budget -> ask.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$AES_CODE"
mkdir -p logs
CFG=$1; THROUGH=${3:-5}
GPU=(-A "$AES_ACCOUNT" -p "$AES_PARTITION" --gres=gpu:"$AES_GPU")
sub() { sbatch --parsable "$@"; }
aok() { echo "--dependency=afterok:$1"; }

j0=$(sub "${GPU[@]}" -J aes-prep slurm/step.sbatch stage_1_prepare.py "$CFG")
jb=$(sub "${GPU[@]}" -J aes-bench "$(aok "$j0")" slurm/step.sbatch stage_1_decode.py "$CFG" --benchmark 500)
N=$(PYTHONPATH=src python scripts/stage_1_decode.py --config "$CFG" --list-shards)
ja=$(sub "${GPU[@]}" -J aes-decode --array=0-$((N - 1)) "$(aok "$jb")" slurm/step.sbatch stage_1_decode.py "$CFG")
jf=$(sub "${GPU[@]}" -J aes-final "$(aok "$ja")" slurm/step.sbatch stage_1_finalize.py "$CFG")
echo "stage 1/2: prep=$j0 bench=$jb decode=$ja (N=$N) finalize=$jf"
[ "$THROUGH" -le 2 ] && exit 0
j3=$(sub "${GPU[@]}" -J aes-s3 "$(aok "$jf")" slurm/step.sbatch stage_3_probes.py "$CFG")
j4=$(sub "${GPU[@]}" -J aes-s4 "$(aok "$j3")" slurm/step.sbatch stage_4_transfer.py "$CFG")
echo "stage 3=$j3 stage 4=$j4"
[ "$THROUGH" -le 3 ] && exit 0
j5a=$(sub "${GPU[@]}" -J aes-s5f "$(aok "$j3")" slurm/step.sbatch stage_5_patching.py "$CFG" --step forced)
j5b=$(sub "${GPU[@]}" -J aes-s5p "$(aok "$j5a")" slurm/step.sbatch stage_5_patching.py "$CFG" --step pairs)
echo "stage 5 forced=$j5a pairs=$j5b; after pairs finish, submit patch shards with:"
echo "  N=\$(python -c \"import pandas as p,yaml,math;print(math.ceil(len(p.read_parquet('$AES_OUTPUTS/patching/<model_tag>/<corpus_set>/full/pairs.parquet'))/500))\")"
echo "  sbatch -A $AES_ACCOUNT -p $AES_PARTITION --gres=gpu:$AES_GPU --array=0-\$((N-1)) slurm/step.sbatch stage_5_patching.py $CFG --step patch"
echo "  then --step heads, --step regimes, --step report, and stage_6_confidence.py (see README)."
