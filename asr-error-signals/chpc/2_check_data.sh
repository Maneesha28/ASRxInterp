#!/usr/bin/env bash
# Step 2: check corpora layout, disk, GPU and Python before spending GPU time.
# Exit 0 if the pilot can start; 1 otherwise. Safe to run anywhere (reads only).
set -uo pipefail
source "$(dirname "$0")/settings.sh"
ok=1
say() { printf '%-44s %s\n' "$1" "$2"; }

echo "== Corpora under $AES_RAW"
L2=$AES_RAW/l2arctic
if [ -d "$L2" ]; then
  nspk=0; nwav=0; ntg=0; missing=()
  for s in ABA SKA YBAA ZHAA BWC LXC NCC TXHC ASI RRBI SVBI TNI HJK HKK YDCK YKWK EBVS ERMS MBMPS NJS HQTV PNV THV TLV; do
    d=$(find "$L2" -maxdepth 3 -type d -name "$s" 2>/dev/null | head -1)
    if [ -n "$d" ] && [ -d "$d/wav" ]; then
      nspk=$((nspk + 1))
      nwav=$((nwav + $(find "$d/wav" -name '*.wav' | wc -l)))
      ntg=$((ntg + $(find "$d/annotation" -name '*.TextGrid' 2>/dev/null | wc -l)))
    else
      missing+=("$s")
    fi
  done
  say "L2-ARCTIC speakers with wav/ (of 24)" "$nspk"
  say "L2-ARCTIC wav files (expect ~26,900)" "$nwav"
  say "L2-ARCTIC annotation TextGrids (~3,600)" "$ntg"
  [ ${#missing[@]} -gt 0 ] && say "missing speakers" "${missing[*]}"
  if [ "$nspk" -eq 0 ]; then
    zips=$(find "$L2" -maxdepth 2 -name '*.zip' | head -3)
    [ -n "$zips" ] && echo "  Found zip files. L2-ARCTIC v5 ships one zip per speaker inside the release zip;" \
      "unzip them: cd $L2 && for z in *.zip; do unzip -q -n \"\$z\"; done"
    ok=0
  fi
  [ "$ntg" -eq 0 ] && echo "  WARNING: no TextGrids; the pronunciation-label validation (Stage 5.4) will be skipped."
else
  say "L2-ARCTIC" "MISSING ($L2)"; ok=0
fi
CMU=$AES_RAW/cmu_arctic
for s in bdl slt clb rms; do
  f=$(find "$CMU" -maxdepth 3 -path "*${s}*" -name txt.done.data 2>/dev/null | head -1)
  if [ -n "$f" ]; then
    n=$(find "$(dirname "$(dirname "$f")")/wav" -name '*.wav' | wc -l)
    say "CMU ARCTIC $s (expect ~1,132 wavs)" "$n"
  else
    say "CMU ARCTIC $s" "MISSING (want $CMU/cmu_us_${s}_arctic/{wav,etc/txt.done.data})"; ok=0
  fi
done
for c in sonos cv_matched fairspeech coraal edacc; do
  [ -e "$AES_RAW/$c" ] && say "$c (not needed for the pilot)" "present" || say "$c (not needed for the pilot)" "absent"
done

echo; echo "== Disk"
mkdir -p "$AES_SCRATCH" 2>/dev/null
df -h "$AES_SCRATCH" | tail -1
avail_kb=$(df -Pk "$AES_SCRATCH" | tail -1 | awk '{print $4}')
[ "$avail_kb" -lt $((200 * 1024 * 1024)) ] && echo "  WARNING: under 200 GB free; the four pilot models with all layers need ~110 GB of hidden states."
du -sh "$AES_OUTPUTS" 2>/dev/null | sed 's/^/  outputs so far: /'

echo; echo "== GPU"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "  no nvidia-smi here (fine on a login node; run again on the GPU node)"
fi

echo; echo "== Python environment"
if aes_activate 2>/dev/null; then
  python - <<'EOF' || ok=0
import importlib, sys
for m in ["torch", "transformers", "jiwer", "pandas", "pyarrow", "sklearn", "statsmodels", "praatio", "soundfile"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:14s} MISSING ({e})"); sys.exit(1)
import torch
print("  cuda available:", torch.cuda.is_available(), "| torch cuda", torch.version.cuda)
EOF
  HF_HUB_OFFLINE=1 python - <<'EOF' || { echo "  run chpc/1_setup_env.sh to download the models"; ok=0; }
from huggingface_hub import snapshot_download
for m in ["openai/whisper-small", "openai/whisper-medium", "openai/whisper-large-v3", "facebook/wav2vec2-large-960h"]:
    snapshot_download(m, local_files_only=True)
    print("  cached:", m)
EOF
else
  echo "  environment $AES_ENV not found: run chpc/1_setup_env.sh"; ok=0
fi

echo
if [ $ok = 1 ]; then echo "READY: bash chpc/3_run_pilot.sh"; exit 0; else echo "NOT READY (see above)"; exit 1; fi
