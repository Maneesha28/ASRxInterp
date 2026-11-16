#!/usr/bin/env bash
# Reproduce every number from the manifests, one config at a time, in the plan's run order.
# Each step stops on failure (ground rule 6). Large jobs are benchmarked first (rule 8).
# On CHPC prefer the SLURM wrappers in slurm/, which run the same commands as array jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
MAIN=(configs/scale/whisper_small_main.yaml configs/scale/whisper_medium_main.yaml
      configs/scale/whisper_large_v3_main.yaml configs/scale/wav2vec2_large_main.yaml)
SONOS=(configs/scale/whisper_small_sonos.yaml configs/scale/whisper_medium_sonos.yaml
       configs/scale/whisper_large_v3_sonos.yaml)

bash scripts/run_pilot.sh
python scripts/stage_0_manifests.py --config configs/scale/whisper_large_v3_main.yaml \
  --corpora sonos l2arctic cmu_arctic cv_matched fairspeech edacc coraal
for c in "${MAIN[@]}" configs/scale/external_whisper_{small,medium,large_v3}.yaml; do  # step 2
  python scripts/stage_1_prepare.py --config "$c"
  python scripts/stage_1_decode.py  --config "$c" --benchmark 500
  python scripts/stage_1_decode.py  --config "$c" --shard all
  python scripts/stage_1_finalize.py --config "$c"
done
for c in "${MAIN[@]}" "${SONOS[@]}"; do                                        # step 3
  python scripts/stage_3_probes.py   --config "$c"
  python scripts/stage_4_transfer.py --config "$c"
done
for c in "${MAIN[@]:0:3}" "${SONOS[@]}"; do                                     # step 4
  python scripts/stage_5_patching.py --config "$c" --step all
done
for c in "${SONOS[@]}"; do                                                     # step 5
  python scripts/stage_6_confidence.py --config "$c"
done
python scripts/make_summary.py --config configs/scale/whisper_large_v3_sonos.yaml
