#!/usr/bin/env python
"""Download every model checkpoint named in the given configs (run on a node with internet)."""
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

models = {"openai/whisper-small"}  # also used by the Stage 1 normalizer cross-check
for p in sys.argv[1:]:
    with open(p) as f:
        m = (yaml.safe_load(f) or {}).get("model")
    if m and "qwen" not in m.lower():
        models.add(m)
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.*", "normalizer.json", "*.tiktoken"]
WEIGHTS = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
for m in sorted(models):
    print("fetching", m, flush=True)
    snap = Path(snapshot_download(m, allow_patterns=PATTERNS))
    if not any((snap / w).exists() for w in WEIGHTS):
        # Some checkpoints (e.g. facebook/wav2vec2-large-960h) have no safetensors file on their main
        # branch, only pytorch_model.bin. Without this fallback their weights were never downloaded.
        print("  no safetensors weights; fetching pytorch_model.bin", flush=True)
        snap = Path(snapshot_download(m, allow_patterns=PATTERNS + ["pytorch_model*.bin"]))
    if not any((snap / w).exists() for w in WEIGHTS):
        sys.exit(f"no weights file found for {m} in {snap}")
    print("  ok:", snap, flush=True)
print("done")
