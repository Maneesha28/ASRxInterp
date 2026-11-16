#!/usr/bin/env python
"""Download every model checkpoint named in the given configs (run on a node with internet)."""
import sys

import yaml
from huggingface_hub import snapshot_download

models = {"openai/whisper-small"}  # also used by the Stage 1 normalizer cross-check
for p in sys.argv[1:]:
    with open(p) as f:
        m = (yaml.safe_load(f) or {}).get("model")
    if m and "qwen" not in m.lower():
        models.add(m)
for m in sorted(models):
    print("fetching", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.*",
                                         "normalizer.json", "*.tiktoken"])
print("done")
