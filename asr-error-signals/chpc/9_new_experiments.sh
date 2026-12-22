#!/usr/bin/env bash
# Step 9 (GPU node): every experiment of the ACL batch, in order of importance. Run after
# chpc/8_get_new_data.sh and after filling in $AES_RAW/cmu_arctic/speaker_labels.csv.
#
#   bash chpc/9_new_experiments.sh                          # everything
#   PARTS="data natives saa" bash chpc/9_new_experiments.sh  # only some parts
#   MODELS="large_v3" bash chpc/9_new_experiments.sh         # only some models (natives, saa, stage13)
#
# Parts (each skips what the ledger says is done; RERUN=1 redoes):
#   data      Speech Accent Archive: cut readings into sentences (GPU aligner, ~20 min), word labels from
#             the IPA transcriptions (CPU), manifests for saa and cmu_arctic_ext
#   natives   per model: decode the extra native CMU ARCTIC speakers, Stage 8 with all natives
#   saa       per model: decode the archive sentences, Stage 8 on the archive
#   stage13   per Whisper model: encoder-direction experiment (small ~40 min, medium ~2 h, large-v3 ~3 h)
#   vibevoice VibeVoice-ASR (own environment): transcribe L2-ARCTIC (annotated), all CMU ARCTIC natives,
#             the archive and the Stage 12 splices (~2-3 h); then Stage 8 (both datasets) and Stage 12
# Afterwards: bash chpc/4_collect_results.sh
set -uo pipefail
source "$(dirname "$0")/settings.sh"
source "$(dirname "$0")/lib.sh"
aes_activate
export HF_HUB_OFFLINE=1
cd "$AES_CODE"
cap_workers
ledger_init
LOG=$AES_LOGS/new_experiments_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

PARTS=${PARTS:-"data natives saa stage13 vibevoice"}
MODELS=${MODELS:-"small medium large_v3 wav2vec2"}
has() { [[ " $PARTS " == *" $1 "* ]]; }
w2v_or_whisper() {  # <dir> <prefix> <model> -> config path
  case $3 in wav2vec2) echo "configs/$1/$2_wav2vec2_large.yaml" ;; *) echo "configs/$1/$2_whisper_$3.yaml" ;; esac
}
with_overrides() { export AES_OVERRIDES; AES_OVERRIDES=$(overrides_for "$1"); }

if has data; then
  state_set new_data ok
  S=configs/saa/saa_whisper_large_v3.yaml
  [ -s "$AES_RAW/cmu_arctic/speaker_labels.csv" ] || echo "WARNING: $AES_RAW/cmu_arctic/speaker_labels.csv missing"
  step new_data saa_align  python scripts/saa_prepare.py --config $S --step align
  step new_data saa_labels python scripts/saa_prepare.py --config $S --step labels
  step new_data manifest_saa     python scripts/stage_0_manifests.py --config $S
  step new_data manifest_natives python scripts/stage_0_manifests.py --config configs/natives/natives_whisper_large_v3.yaml
fi

if has natives; then
  for m in $MODELS; do
    cfg=$(w2v_or_whisper natives natives "$m"); run=$(run_name_of "$cfg"); state_set "$run" ok
    with_overrides "$cfg"
    step "$run" decode python scripts/stage_1_decode.py --config "$cfg" --shard all
    step "$run" stage8 python scripts/stage_8_accent_penalty.py --config "$cfg"
    unset AES_OVERRIDES
  done
fi

if has saa; then
  for m in $MODELS; do
    cfg=$(w2v_or_whisper saa saa "$m"); run=$(run_name_of "$cfg"); state_set "$run" ok
    with_overrides "$cfg"
    step "$run" decode python scripts/stage_1_decode.py --config "$cfg" --shard all
    step "$run" stage8 python scripts/stage_8_accent_penalty.py --config "$cfg"
    unset AES_OVERRIDES
  done
fi

if has stage13; then
  for m in $MODELS; do
    [ "$m" = wav2vec2 ] && continue
    cfg=configs/pilot_whisper_$m.yaml; run=$(run_name_of "$cfg"); state_set "$run" ok
    with_overrides "$cfg"
    step "$run" stage13 python scripts/stage_13_encoder_direction.py --config "$cfg"
    unset AES_OVERRIDES
  done
fi

if has vibevoice; then
  state_set vibevoice ok
  VV=$AES_SCRATCH/envs/vibevoice
  if [ ! -x "$VV/bin/python" ]; then
    echo "!!! no VibeVoice environment at $VV: run chpc/8_get_new_data.sh on a login node first"
    state_set vibevoice skipped
  else
    step vibevoice decode "$VV/bin/python" scripts/decode_vibevoice.py --manifests "$AES_MANIFESTS" \
      --outputs "$AES_OUTPUTS" --corpora l2arctic cmu_arctic cmu_arctic_ext saa splice --annotated-only
    for v in arctic saa splice; do
      step vibevoice "words_$v" python scripts/hyps_to_words.py --config configs/vibevoice/vibevoice_$v.yaml
    done
    step vibevoice stage8_arctic python scripts/stage_8_accent_penalty.py --config configs/vibevoice/vibevoice_arctic.yaml
    step vibevoice stage8_saa    python scripts/stage_8_accent_penalty.py --config configs/vibevoice/vibevoice_saa.yaml
    step vibevoice stage12       python scripts/stage_12_splice.py --config configs/vibevoice/vibevoice_splice.yaml --step analyze
  fi
fi

print_state
echo "Log: $LOG"
echo "Next: bash chpc/4_collect_results.sh"
