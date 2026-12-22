"""Run configuration: one YAML per run, plus resolved paths.

Path roots can be overridden with environment variables so the same configs work
locally and on CHPC (where data and outputs live on scratch):
  AES_ROOT      repository root (default: two levels above this file's package)
  AES_RAW       raw corpora (default: $AES_ROOT/data/raw)
  AES_MANIFESTS manifests (default: $AES_ROOT/data/manifests)
  AES_OUTPUTS   outputs (default: $AES_ROOT/outputs)
"""
from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS: dict[str, Any] = {
    "run_name": None,
    "model": "openai/whisper-small",
    "corpora": ["l2arctic", "cmu_arctic"],
    "group_scheme": "native",
    "seed": 13,
    "device": "auto",
    "dtype": "float16",
    "batch_size": 32,
    "num_workers": 4,
    "utts_per_shard": 2000,
    "max_utts_per_corpus": None,  # smoke tests only
    "decode": {
        "num_beams": 1, "do_sample": False, "language": "en", "task": "transcribe",
        "max_new_tokens": 128,
    },
    "acts": {
        "enabled": True,
        "variants": ["pre", "post"],
        "fixed_depths": [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0],
        "extra_layers": [],
        "all_layers": False,  # store every decoder layer for every word (pilot-size corpora only)
        "sweep_fraction": 0.10,
        "sweep_cap_words": 150000,
        "max_words_per_shard": 50000,
    },
    "ablation": {"enabled": True, "n_avg_utts": 1000},
    "checks": {"b2_n_utts": 100, "a4_n_utts": 100, "wer_normalizer_max_diff": 0.01},
    "a1": {"enforce": False, "max_nonnative_wer": 0.15, "max_native_wer": 0.03},
    "budget": {"stage12_gpu_hours": None, "benchmark_utts": 500},
    "probes": {
        "l2_grid": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        "max_iter": 200,
        "n_folds": 5,
        "n_hash": 65536,
        "n_boot": 1000,
        "min_speakers_inferential": 20,
        "group_balanced_main_fit": True,
        "mixed_model_max_words": 50000,
    },
    "transfer": {
        "low_power_errors": 500,
        "n_split_half": 20,
        "flag_rate": 0.10,
        "intercept_refit_words": 200,
        "random_group_reps": 1,
    },
    "patching": {
        "max_instances": 10000,
        "sources_per_side": 2,
        "min_gap": 1.0,
        "right_min_prob": 0.5,
        "dtype": "float16",
        "e1_fp32_sample": 20,
        "n_heads_layers": 3,
        "g2_dev_pairs": 200,
        "only_free_decoding_errors": False,
        "max_pairs_per_batch_group": 1,
    },
    "regimes": {"median_from": "development"},
    "confidence": {
        "dro_step": 0.01,
        "dro_outer_iters": 300,
        "dro_inner_iters": 5,
        "flag_budget": 0.10,
        "external_corpora": [],
    },
    "explore": {
        "n_boot": 200,
        "n_folds": 5,
        "extra_schemes": [],          # extra group schemes reported descriptively, e.g. [l1, gender]
        "eval": "dev_cv",             # dev_cv (speaker-grouped CV on development) or confirmation
        "conf_thresholds": [0.5, 0.9],
        "budgets": [0.02, 0.05, 0.10, 0.15, 0.20, 0.30],
        "lens_max_words": 200000,
        "mlp_hidden": 256,
        "mlp_epochs": 30,
    },
    "paths": {},
}


def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Paths:
    root: Path
    raw: Path
    manifests: Path
    outputs: Path

    @property
    def words(self) -> Path:
        return self.outputs / "words"

    @property
    def acts(self) -> Path:
        return self.outputs / "acts"

    @property
    def probes(self) -> Path:
        return self.outputs / "probes"

    @property
    def patching(self) -> Path:
        return self.outputs / "patching"

    @property
    def reports(self) -> Path:
        return self.outputs / "reports"


class Config(dict):
    """dict with attribute access for top-level keys and some derived helpers."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    @property
    def model_tag(self) -> str:
        return model_tag(self["model"])

    @property
    def words_tag(self) -> str:
        """Folder name for Stage 1 word tables. Defaults to the model tag; an intervention run
        (Stage 11) sets its own, so its word tables never mix with the plain model's."""
        return self.get("words_tag") or self.model_tag

    @property
    def family(self) -> str:
        return model_family(self["model"])

    @property
    def corpus_set(self) -> str:
        return "+".join(self["corpora"])

    @property
    def paths(self) -> Paths:
        p = self.get("paths") or {}
        root = Path(os.environ.get("AES_ROOT", p.get("root", PKG_ROOT)))
        # On CHPC, data and outputs default to scratch even if chpc/settings.sh was not sourced,
        # so a stage run by hand never writes into the code folder in $HOME.
        scratch = Path("/scratch/general/vast") / os.environ.get("USER", "_") / "aes"
        base = scratch if ("AES_ROOT" not in os.environ and "root" not in p and scratch.is_dir()) else root
        raw = Path(os.environ.get("AES_RAW", p.get("raw", base / "data" / "raw")))
        man = Path(os.environ.get("AES_MANIFESTS", p.get("manifests", base / "data" / "manifests")))
        out = Path(os.environ.get("AES_OUTPUTS", p.get("outputs", base / "outputs")))
        return Paths(root, raw, man, out)


def load_config(path: str | os.PathLike) -> Config:
    """Load a run config. The environment variable AES_OVERRIDES may hold a YAML/JSON mapping
    that is merged on top (e.g. AES_OVERRIDES='{batch_size: 96, num_workers: 12}'); it is
    recorded in every report's config dump."""
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    ov = os.environ.get("AES_OVERRIDES", "").strip()
    if ov:
        extra = yaml.safe_load(ov) or {}
        if not isinstance(extra, dict):
            raise ValueError(f"AES_OVERRIDES must be a mapping, got {ov!r}")
        user = _deep_update(user, extra)
        user["overrides_applied"] = extra
    cfg = Config(_deep_update(DEFAULTS, user))
    if not cfg.get("run_name"):
        cfg["run_name"] = Path(path).stem
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def model_tag(checkpoint: str) -> str:
    return checkpoint.rstrip("/").split("/")[-1]


def model_family(checkpoint: str) -> str:
    c = checkpoint.lower()
    if "whisper" in c:
        return "whisper"
    if "wav2vec2" in c:
        return "ctc"
    if "qwen2-audio" in c:
        return "qwen"
    if "vibevoice" in c:
        return "llm"          # decoded outside the pipeline (scripts/decode_vibevoice.py); behavioural stages only
    raise ValueError(f"Unknown model family for {checkpoint}")


def depth_to_layer(frac: float, n_layers: int) -> int:
    """Decoder depth fraction -> hidden-state index (0 = embeddings, n_layers = last block).

    Rounds half up, so Whisper-small (12 layers) gives [3, 5, 6, 8, 9, 11, 12] and
    large-v3 (32 layers) gives [8, 12, 16, 20, 24, 28, 32] as in the plan.
    """
    return int(math.floor(frac * n_layers + 0.5))


def depth_layers(cfg: Config, n_layers: int) -> list[int]:
    """The plan's seven fixed depths (plus extra_layers), regardless of all_layers."""
    layers = {depth_to_layer(f, n_layers) for f in cfg["acts"]["fixed_depths"]}
    layers |= {int(x) for x in cfg["acts"].get("extra_layers", [])}
    return sorted(layers)


def fixed_layers(cfg: Config, n_layers: int) -> list[int]:
    """Layers stored for every word: the fixed depths, or all of them with acts.all_layers."""
    if cfg["acts"].get("all_layers"):
        return list(range(n_layers + 1))
    return depth_layers(cfg, n_layers)
