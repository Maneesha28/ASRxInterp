"""Stages 10 (logit lens on matched words) and 11 (cross-attention scaling)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_10_where as s10  # noqa: E402
import stage_11_intervene as s11  # noqa: E402


def tiny_whisper():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(0)
    c = WhisperConfig(vocab_size=100, d_model=16, encoder_layers=2, decoder_layers=3, encoder_attention_heads=2,
                      decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=8,
                      max_source_positions=20, max_target_positions=20, pad_token_id=0, bos_token_id=1,
                      eos_token_id=2, decoder_start_token_id=1)
    return WhisperForConditionalGeneration(c).eval()


def test_scaled_cross_attention_controls_audio_use():
    m = tiny_whisper()
    ids = torch.tensor([[1, 5, 7, 9]])
    e1, e2 = torch.randn(1, 20, 16), torch.randn(1, 20, 16)

    def logits(e):
        with torch.no_grad():
            return m(encoder_outputs=(e,), decoder_input_ids=ids).logits
    assert not torch.allclose(logits(e1), logits(e2))
    with s11.scaled_cross_attention(m, [0, 1, 2], 0.0):        # no audio reaches the decoder
        assert torch.allclose(logits(e1), logits(e2), atol=1e-6)
    with s11.scaled_cross_attention(m, [2], 2.0):               # only the last layer, doubled
        out = logits(e1)
    assert not torch.allclose(out, logits(e1))
    assert torch.allclose(logits(e1), logits(e1))               # hooks removed afterwards
    with s11.scaled_cross_attention(m, [0, 1, 2], 1.0):        # alpha 1 adds no hooks
        assert all(not m.model.decoder.layers[i].encoder_attn.out_proj._forward_hooks for i in range(3))


def test_conditions_and_tags():
    assert s11.parse_condition("base") == ("base", 1.0)
    assert s11.parse_condition("late:1.2") == ("late", 1.2)
    with pytest.raises(ValueError):
        s11.parse_condition("mid:1.2")
    cfg = {"model": "openai/whisper-small"}
    from aes.config import Config
    assert s11.cond_tag(Config(cfg), "late", 1.5) == "whisper-small__xattn_late_1.5"
    assert s11.cond_tag(Config(cfg), "base", 1.0) == "whisper-small__xattn_base"


def _frames(seed, c_err, n_err):
    """Matched-position word table: 40 keys, 4 native and 12 canonical non-native speakers."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(40):
        for s in range(4):
            rows.append({"utt_id": f"n{s}_{k // 8}", "ref_idx": k % 8, "cls": "N", "spk": f"n{s}", "key_code": k,
                         "err": float(rng.random() < n_err)})
        for s in range(12):
            rows.append({"utt_id": f"c{s}_{k // 8}", "ref_idx": k % 8, "cls": "C", "spk": f"c{s}", "key_code": k,
                         "err": float(rng.random() < c_err)})
    return pd.DataFrame(rows)


def test_outcomes_paired_change():
    base = _frames(0, 0.30, 0.05)
    cond = base.copy()
    flip = (cond.cls == "C") & (cond.err == 1) & (np.arange(len(cond)) % 2 == 0)   # fix half the C errors
    cond.loc[flip, "err"] = 0.0
    rb = s11.outcomes(base, base, 200, 1, True)
    rc = s11.outcomes(base, cond, 200, 1, False)
    assert rc["dP1"] == pytest.approx(rc["P1"] - rb["P1"], abs=1e-9)
    assert rc["dP1_hi"] < 0 and rc["d_err_N"] == 0
    assert rc["d_err_C"] < 0


def test_late_layers_from_restoration_map(tmp_path, monkeypatch):
    from aes.config import load_config
    from aes.runlog import Report
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump({"run_name": "r", "model": "openai/whisper-small", "corpora": ["l2arctic"],
                                    "paths": {"root": str(tmp_path), "outputs": str(tmp_path / "o")}}))
    for v in ("AES_ROOT", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    cfg = load_config(cfgp)
    rep = Report("11", cfg, title="t")
    assert s11.late_layers(cfg, 12, "base", rep) == list(range(8, 12))    # fallback: last 30%
    d = cfg.paths.reports / "stage_5" / "base"
    d.mkdir(parents=True)
    rest = [0.0, 0.01, 0.0, 0.02, 0.0, 0.01, 0.05, 0.12, 0.2, 0.4, 0.08, 0.03]
    pd.DataFrame([{"split": "development", "row_kind": "single", "comp": "cross", "pair_type": "all", "layer": l,
                   "mean_restoration": v} for l, v in enumerate(rest)]).to_csv(d / "restoration_map.csv", index=False)
    assert s11.late_layers(cfg, 12, "base", rep) == [7, 8, 9]


class _FakeRunner:
    def __init__(self, d=8, V=30, n_dec=2):
        torch.manual_seed(1)
        self.n_dec, self.n_prefix = n_dec, 3
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.suppress = torch.tensor([0])
        self.begin_suppress = torch.tensor([1])

        class M(torch.nn.Module):
            pass
        self.model = M()
        self.model.model = M()
        self.model.model.decoder = M()
        self.model.model.decoder.layer_norm = torch.nn.LayerNorm(d)
        self.model.proj_out = torch.nn.Linear(d, V, bias=False)


def test_lens_matches_direct_computation(monkeypatch):
    r = _FakeRunner()
    n, d = 7, 8
    W = pd.DataFrame({"utt_id": [f"u{i}" for i in range(n)], "word_idx": range(n), "corpus": "c"})
    Hs = {l: np.random.default_rng(l).normal(size=(n, d)).astype(np.float32) for l in range(3)}
    monkeypatch.setattr(s10, "attach_hidden", lambda cfg, key, layer, state, tier: (key.copy(), Hs[layer]))
    ref = np.array([5, 6, 7, 8, 9, -1, 0])
    first = np.array([True, False, False, False, False, False, False])
    lp, top = s10.lens(None, r, W, ref, first, [0, 1, 2])
    for l in range(3):
        h = torch.from_numpy(Hs[l])
        if l < r.n_dec:
            h = r.model.model.decoder.layer_norm(h)
        lg = r.model.proj_out(h).float()
        lg[:, 0] = -np.inf
        lg[0, 1] = -np.inf
        want = torch.log_softmax(lg, -1).detach().numpy()
        for i in range(n):
            if ref[i] < 0:
                assert np.isnan(lp[i, l]) and not top[i, l]
            elif ref[i] == 0:
                assert lp[i, l] == -np.inf                     # suppressed token
            else:
                assert lp[i, l] == pytest.approx(want[i, ref[i]], abs=1e-5)
                assert top[i, l] == (want[i].argmax() == ref[i])


def _cached(model):
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(model, "config.json"), str)


@pytest.mark.skipif(not _cached("openai/whisper-tiny"), reason="whisper-tiny not in the local HF cache")
def test_decode_condition_writes_separate_tables(tmp_path, monkeypatch):
    """Real decoding with whisper-tiny: each condition writes its own word tables, and scaling changes
    the model's output distribution."""
    import soundfile as sf
    from aes.config import load_config
    from aes.data.manifest import finalize
    from aes.decode.driver import load_stage1
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for v in ("AES_ROOT", "AES_RAW", "AES_MANIFESTS", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    man = tmp_path / "m"
    man.mkdir()
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 2) / 16000
    for corpus, native in (("l2arctic", False), ("cmu_arctic", True)):
        rows = []
        for k in range(3):
            p = tmp_path / "a" / corpus / f"{k}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            x = 0.1 * np.sin(2 * np.pi * (200 + 50 * k) * t) * (np.sin(2 * np.pi * 3 * t) > 0) \
                + 0.01 * rng.standard_normal(len(t))
            sf.write(p, x.astype(np.float32), 16000)
            rows.append({"utt_id": f"{corpus}/S{k % 2}/u{k}", "speaker_id": f"S{k % 2}", "audio_path": str(p),
                         "ref_text": "the quick brown fox", "sentence_id": f"s{k}", "split": "development",
                         "native": native, "has_phone_annotation": not native, "duration_s": 2.0})
        finalize(pd.DataFrame(rows), corpus).to_parquet(man / f"{corpus}.parquet", index=False)
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump({
        "run_name": "t11", "model": "openai/whisper-tiny", "corpora": ["l2arctic", "cmu_arctic"], "seed": 13,
        "device": "cpu", "dtype": "float32", "batch_size": 3, "num_workers": 0, "utts_per_shard": 2,
        "decode": {"num_beams": 1, "do_sample": False, "language": "en", "task": "transcribe",
                   "max_new_tokens": 16},
        "paths": {"root": str(tmp_path), "manifests": str(man), "outputs": str(tmp_path / "o")}}))
    cfg = load_config(cfgp)
    sub = s11.utterance_subset(cfg)
    assert {c: len(d) for c, d in sub.items()} == {"l2arctic": 3, "cmu_arctic": 3}
    from aes.decode.driver import make_runner
    runner = make_runner(cfg)
    lps = {}
    for scope, alpha in (("base", 1.0), ("all", 0.0)):
        c = s11.condition_cfg(cfg, s11.cond_tag(cfg, scope, alpha))
        s11.decode_condition(c, runner, sub, list(range(runner.n_dec)) if scope == "all" else [], alpha)
        w, d, u, st = load_stage1(c)
        assert set(u.utt_id) == set(pd.concat(sub.values()).utt_id)
        assert all(s["b1_match"] == s["b1_total"] for s in st)        # forced pass reproduces the decode
        lps[scope] = u.set_index("utt_id").hyp_text
        assert (tmp_path / "o" / "words" / c.words_tag / "l2arctic" / "shard_0001").exists()
    # with cross-attention switched off, the transcript no longer depends on the audio
    assert lps["all"].nunique() == 1
    assert not any(m._forward_hooks for m in runner.model.modules())
