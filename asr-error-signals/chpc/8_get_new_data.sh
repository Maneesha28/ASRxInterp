#!/usr/bin/env bash
# Step 8 (once, on a LOGIN node: it needs internet). New data and the third model family.
#
#   bash chpc/8_get_new_data.sh
#
#   1. all 18 CMU ARCTIC speakers (Hugging Face copy) -> $AES_RAW/cmu_arctic
#      and three clips per extra speaker for the listening check -> $AES_OUTPUTS/listening
#   2. Speech Accent Archive (OSF, ~1.4 GB, CC BY-NC-SA 4.0) -> $AES_RAW/saa
#   3. a separate environment for VibeVoice-ASR (needs transformers >= 5.3; the main env stays on 4.57)
#      -> $AES_SCRATCH/envs/vibevoice, and the model (~17 GB) -> $HF_HUB_CACHE on scratch
# Every part skips what is already there, so it can be rerun after a failure.
#
# Afterwards (by hand): listen to the clips and fill in the 'native' column of
#   $AES_RAW/cmu_arctic/speaker_labels.csv   (yes / no / unsure)
# then run the experiments on the GPU node: bash chpc/9_new_experiments.sh
#
# Scratch purges files nobody opens for 60 days. To download again: rerun this script.
set -uo pipefail
source "$(dirname "$0")/settings.sh"
aes_activate
cd "$AES_CODE"
mkdir -p "$AES_LOGS"
LOG=$AES_LOGS/get_new_data_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
fail=0

echo "################ 1. CMU ARCTIC, all speakers"
python scripts/convert_hf_cmu_arctic.py --out "$AES_RAW/cmu_arctic" --all || fail=1
python scripts/cmu_listening.py --raw "$AES_RAW/cmu_arctic" --out "$AES_OUTPUTS/listening" || fail=1

echo "################ 2. Speech Accent Archive"
python -c "import openpyxl" 2>/dev/null || pip install openpyxl     # to read the speaker sheet
python scripts/saa_download.py --out "$AES_RAW/saa" || fail=1

echo "################ 3. VibeVoice-ASR environment and model"
VV=$AES_SCRATCH/envs/vibevoice
if [ ! -x "$VV/bin/python" ]; then
  python -m venv "$VV" || fail=1
fi
"$VV/bin/pip" install --upgrade pip >/dev/null
"$VV/bin/python" -c "import torch" 2>/dev/null || \
  "$VV/bin/pip" install "torch==$AES_TORCH_VERSION" --index-url "$AES_TORCH_INDEX" || fail=1
"$VV/bin/pip" install "transformers>=5.3.0" accelerate soundfile scipy pandas pyarrow librosa huggingface_hub || fail=1
"$VV/bin/python" - <<'EOF' || fail=1
from huggingface_hub import snapshot_download
from transformers import VibeVoiceAsrForConditionalGeneration  # noqa: F401  (checks the installed version)
p = snapshot_download("microsoft/VibeVoice-ASR-HF")
print("VibeVoice-ASR-HF cached at", p)
EOF
python -c "from transformers import Wav2Vec2ForCTC; Wav2Vec2ForCTC.from_pretrained('facebook/wav2vec2-large-960h')" \
  >/dev/null 2>&1 || fail=1     # the forced aligner (normally cached already)

echo
if [ $fail = 0 ]; then echo "All downloads done."; else echo "SOME PART FAILED: read the log above ($LOG) and rerun."; fi
echo "Next:"
echo "  1. Copy the clips to your laptop and listen:  scp -r <you>@<login>:$AES_OUTPUTS/listening ."
echo "  2. Fill in the 'native' column (yes/no/unsure) of $AES_RAW/cmu_arctic/speaker_labels.csv"
echo "  3. On the GPU node: bash chpc/9_new_experiments.sh"
exit $fail
