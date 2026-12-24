"""ACL batch: Speech Accent Archive preparation, extra CMU ARCTIC natives, Stage 13 directions and hook,
external-transcript word tables, and Stage 8 on a corpus with its own word-label file."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage_13_encoder_direction as s13  # noqa: E402

from aes.data import saa  # noqa: E402


# ------------------------------------------------------------------ Speech Accent Archive
def test_paragraph_and_alignment_handles_merges_splits_and_noise():
    assert len(saa.paragraph_words()) == 69 and len(saa.BROAD_GA) == 69
    toks = list(saa.BROAD_GA)
    i_need = toks.index("nid")
    toks[i_need:i_need + 2] = ["nidə"]                       # "need a" written as one word
    i_bro = toks.index("bɹʌðəɹ")
    toks[i_bro:i_bro + 1] = ["bɹʌ", "ðəɹ"]                   # "brother" written as two
    text = "Speaker 1\n\n[" + " ".join(toks[:5]) + " ʔ " + " ".join(toks[5:]) + "]"   # stray glottal stop
    assert "ʔ" not in saa.ipa_tokens(text)
    al = saa.align_to_paragraph(saa.ipa_tokens(text))
    kinds = [a["kind"] for a in al]
    assert kinds[i_need] == kinds[i_need + 1] == "merged"
    assert al[i_bro]["kind"] == "split" and al[i_bro]["token"] == "bɹʌðəɹ"
    assert kinds.count("match") == 69 - 3


def test_broad_and_narrow_forms():
    assert saa.broad("pʰl̥iiːz") == "pliiz"
    assert saa.broad("hɚ") == saa.broad("hɜɹ") == "həɹ"
    assert saa.broad("ʧiːz") == "tʃiz"
    assert len(saa.narrow("pʰiːz")) > len(saa.broad("pʰiːz"))


def test_labels_compare_with_native_forms():
    words = saa.paragraph_words()
    T = {}
    for k in range(4):                                          # natives read the templates
        T[f"english{k}"] = "[" + " ".join(saa.BROAD_GA) + "]"
    nn = list(saa.BROAD_GA)
    nn[0] = "pliːz"                                             # same phonemes, longer vowel: canonical
    nn[1] = "kol"                                               # different vowel: deviant
    T["mandarin1"] = "[" + " ".join(nn) + "]"
    W = saa.label_words(saa.word_table(T, {f"english{k}" for k in range(4)}), min_native=2)
    m = W[W.speaker == "mandarin1"].set_index("para_idx")
    assert m.loc[0, "deviant"] == 0 and m.loc[1, "deviant"] == 1 and m.loc[2, "deviant"] == 0
    assert m.loc[0, "narrow_excess"] > m.loc[2, "narrow_excess"]   # the length mark is accent the label misses
    assert W[W.native].deviant.isna().all()
    assert len(words) == W.para_idx.nunique()


# ------------------------------------------------------------------ extra CMU ARCTIC natives
def test_cmu_arctic_ext_builder(tmp_path):
    from aes.data.builders import build
    raw = tmp_path / "raw"
    for spk in ("awb", "ksp", "bdl"):
        d = raw / "cmu_arctic" / f"cmu_us_{spk}_arctic"
        (d / "wav").mkdir(parents=True)
        (d / "etc").mkdir()
        sf.write(d / "wav" / "arctic_a0001.wav", np.zeros(1600, np.float32), 16000)
        (d / "etc" / "txt.done.data").write_text('( arctic_a0001 "Author of the danger trail." )\n')
    (raw / "cmu_arctic" / "speaker_labels.csv").write_text(
        "speaker,native,accent,note\nawb,yes,Scottish,\nksp,no,Indian,\nbdl,yes,,original speaker\n")
    m = build("cmu_arctic_ext", raw, 13)
    assert list(m.speaker_id) == ["awb"] and m.native.all() and m.corpus.eq("cmu_arctic_ext").all()
    assert m.dialect_region.iloc[0] == "Scottish"


# ------------------------------------------------------------------ Stage 13
def _vectors(seed=0, d=32, n_keys=60):
    """C = N + 0.8 * v (one accent direction) + noise, at matched keys; half development, half confirmation."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    rows, X = [], []
    for k in range(n_keys):
        word = rng.standard_normal(d) * 2
        for s in range(8):
            cls = "N" if s < 3 else "C"
            split = "development" if s % 2 == 0 else "confirmation"
            X.append(word + (0.8 * v if cls == "C" else 0) + 0.3 * rng.standard_normal(d))
            rows.append({"utt_id": f"u{k}_{s}", "ref_idx": 0, "cls": cls, "key": f"k{k}", "split": split,
                         "spk": f"s{s}"})
    return pd.DataFrame(rows), np.array(X, np.float32), v


def test_directions_recover_the_planted_accent_direction():
    W, X, v = _vectors()
    U, info = s13.directions(W, X, 99)          # a seed different from the one that drew v
    assert abs(float(U["accent_k1"][0] @ v)) > 0.95
    assert U["accent_k8"].shape == (8, 32) and np.allclose(U["accent_k8"] @ U["accent_k8"].T, np.eye(8), atol=1e-5)
    D = pd.DataFrame(s13.diagnostics(W, X, U, info, 3)).set_index("direction")
    assert D.loc["accent_k1", "conf_gap_along"] > 0.7 and D.loc["random_k8", "conf_gap_along"] < 0.6
    assert D.loc["accent_k1", "probe_conf_accuracy"] > 0.5


def test_subspace_hook_sets_speech_frames_to_the_native_mean():
    from transformers import WhisperConfig, WhisperForConditionalGeneration
    torch.manual_seed(0)
    c = WhisperConfig(vocab_size=100, d_model=16, encoder_layers=2, decoder_layers=1, encoder_attention_heads=2,
                      decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=8,
                      max_source_positions=20, max_target_positions=20, pad_token_id=0, bos_token_id=1,
                      eos_token_id=2, decoder_start_token_id=1)
    model = WhisperForConditionalGeneration(c).eval()

    class R:
        pass
    r = R()
    r.model, r.device = model, torch.device("cpu")
    r.process_batch = lambda rows, *a, **k: None
    sm = s13.SpeechMask(pd.DataFrame({"utt_id": ["u", "u"], "ref_idx": [0, 1], "start": [0.1, 0.2],
                                      "end": [0.2, 0.25]}))        # speech = frames 0..17 at 50 frames/s
    U = np.eye(16, dtype=np.float32)[:2]
    mu = np.arange(16, dtype=np.float32)
    cap = {}
    h = model.model.encoder.layers[1].register_forward_hook(lambda m, i, o: cap.__setitem__("x", s13.block_output(o)))
    feats = torch.randn(1, 8, 40)
    with torch.no_grad():
        model.model.encoder(feats)
        before = cap["x"].clone()
        with s13.subspace_to_native(r, 0, U, mu, sm):
            r.process_batch([{"utt_id": "u"}])                    # sets the mask, as run_shard does
            model.model.encoder(feats)
        cap0 = {}                                                  # layer 1's input = layer 0's modified output
        h0 = model.model.encoder.layers[1].register_forward_pre_hook(lambda m, a: cap0.__setitem__("x", a[0]))
        with s13.subspace_to_native(r, 0, U, mu, sm):
            r.process_batch([{"utt_id": "u"}])
            model.model.encoder(feats)
        after_l0 = cap0["x"]
        h0.remove()
    h.remove()
    speech = slice(0, 18)
    assert torch.allclose(after_l0[0, speech, :2], torch.tensor(mu[:2]).expand(18, 2), atol=1e-5)
    assert not torch.allclose(after_l0[0, 18:, :2], torch.tensor(mu[:2]).expand(2, 2))
    assert not torch.allclose(before, cap["x"])                   # the change propagates to later layers
    assert r.process_batch.__name__ == "<lambda>"                 # wrapper removed afterwards


# ------------------------------------------------------------------ external transcripts -> Stage 8 with a label file
@pytest.fixture
def saa_like(tmp_path, monkeypatch):
    """A Speech-Accent-Archive-like corpus: 6 transcribed natives (3 US-born), 10 non-natives and 4 natives
    without a transcription, 4 sentences each; external transcripts with errors planted on canonical non-native
    words; a word-label file. Transcribed natives 'skip' some words (broad missing, always an error); these
    must be dropped. Untranscribed natives have no label rows and a higher error rate."""
    for v in ("AES_ROOT", "AES_RAW", "AES_MANIFESTS", "AES_OUTPUTS", "AES_OVERRIDES"):
        monkeypatch.delenv(v, raising=False)
    from aes.align.normalize import split_reference
    from aes.data.manifest import finalize
    rng = np.random.default_rng(0)
    man_dir, out = tmp_path / "m", tmp_path / "o"
    man_dir.mkdir()
    rows, hyps, labels = [], [], []
    for s in range(20):
        native = s < 6 or s >= 16
        transcribed = s < 16
        name = f"english{s}" if native else f"spanish{s}"
        p = tmp_path / "a" / f"{name}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, (0.05 * rng.standard_normal(16000 * 8)).astype(np.float32), 16000)
        for k, sent in enumerate(saa.SENTENCES):
            uid = f"{name}/s{k}"
            rows.append({"utt_id": uid, "speaker_id": name, "audio_path": str(p), "start_s": 2.0 * k,
                         "end_s": 2.0 * k + 2.0, "duration_s": 2.0, "ref_text": sent,
                         "split": "development" if s % 2 else "confirmation", "native": native,
                         "first_language": "English" if native else "Spanish", "has_phone_annotation": transcribed,
                         "dialect_region": "usa" if s < 3 else ("uk" if native else "spain")})
            words = split_reference(sent, "saa")[0]
            hyp = []
            for i, w in enumerate(words):
                dev = None if native else int(rng.random() < 0.3)
                skipped = native and transcribed and rng.random() < 0.15
                p_err = 1.0 if skipped else (0.06 if not transcribed else 0.02 if native else 0.25 if dev else 0.10)
                hyp.append("zzz" if rng.random() < p_err else w)
                if transcribed:
                    labels.append({"utt_id": f"saa/{uid}", "ref_idx": i, "deviant": dev,
                                   "broad": None if skipped else "x", "narrow_excess": rng.random()})
            hyps.append({"utt_id": f"saa/{uid}", "hyp_text": " ".join(hyp)})
    M = pd.DataFrame(rows)
    M["utt_id"] = "saa/" + M.utt_id
    finalize(M, "saa").to_parquet(man_dir / "saa.parquet", index=False)
    (out / "hyps" / "VibeVoice-ASR-HF" / "saa").mkdir(parents=True)
    pd.DataFrame(hyps).to_parquet(out / "hyps" / "VibeVoice-ASR-HF" / "saa" / "chunk_0000.parquet", index=False)
    (out / "word_labels").mkdir(parents=True)
    pd.DataFrame(labels).to_parquet(out / "word_labels" / "saa.parquet", index=False)
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump({
        "run_name": "vv_t", "model": "microsoft/VibeVoice-ASR-HF", "corpora": ["saa"], "seed": 13, "num_workers": 0,
        "acts": {"enabled": False}, "ablation": {"enabled": False}, "probes": {"n_boot": 100},
        "paths": {"root": str(tmp_path), "manifests": str(man_dir), "outputs": str(out)}}))
    return cfgp


def test_external_transcripts_feed_stage8_with_a_label_file(saa_like, monkeypatch):
    import hyps_to_words
    import stage_8_accent_penalty as s8
    from aes.config import load_config
    from aes.decode.driver import load_stage1
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(saa_like)])
    assert hyps_to_words.main() == 0
    cfg = load_config(saa_like)
    w, d, u, _ = load_stage1(cfg)
    assert len(u) == 80 and u.snr_est.notna().all() and w.conf_min.isna().all()
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(saa_like), "--n-boot", "100"])
    s8.main()
    rd = cfg.paths.reports / "stage_8" / "vv_t"
    R = pd.read_csv(rd / "decisive_tests.csv")
    p1 = R[(R.id == "P1") & (R.contrast == "C - N")].iloc[0]
    assert 0.05 < p1.estimate < 0.12      # planted 0.10 - 0.02; skipped native words dropped, else P1 < 0
    dc = R[(R.id == "P1") & (R.contrast == "D - C (check)")].iloc[0]
    assert dc.estimate > 0.05                                     # planted: 0.25 - 0.10
    assert (rd / "p1_by_snr.csv").exists() and (rd / "p1_by_narrow_excess.csv").exists()
    assert "word labels read (saa)" in (rd / "report.md").read_text()
    V = pd.read_csv(rd / "p1_by_native_set.csv").set_index("natives")
    main, plus, us = V.iloc[0], V.iloc[1], V.iloc[2]
    assert main.n_native_speakers == 6 and plus.n_native_speakers == 10 and us.n_native_speakers == 3
    assert abs(main.P1 - p1.estimate) < 1e-9                      # main row = the primary analysis
    assert plus.err_N > main.err_N and plus.P1 < main.P1           # untranscribed natives: conservative
    assert main.err_N < 0.04                                       # skipped words are not counted


def test_saa_speakers_include_untranscribed_natives_and_read_the_sheet(tmp_path):
    import saa_prepare
    raw = tmp_path / "raw" / "saa"
    (raw / "txt").mkdir(parents=True)
    (raw / "flac").mkdir()
    for n in ["english1", "spanish1"]:
        (raw / "txt" / f"{n}.txt").write_text("[pliz]")
    for n in ["english1", "english2", "spanish1", "spanish2"]:
        (raw / "flac" / f"{n}.flac").write_bytes(b"")
    pd.DataFrame({"speakerid": [1, 2, 3, 4], "speech_sample": ["english1.mp3", "english2.mp3", "spanish1.mp3",
                                                               "spanish2.mp3"],
                  "country": ["usa", "uk", "spain", "mexico"], "onset_age": [0, 0, 8, 10]}
                 ).to_excel(raw / "speaker_information.xlsx", index=False)

    class C:
        class paths:
            pass
    C.paths.raw = tmp_path / "raw"
    sp = saa_prepare.speakers(C).set_index("name")
    assert list(sp.index) == ["english1", "english2", "spanish1"]   # untranscribed non-native left out
    assert sp.transcribed.to_dict() == {"english1": True, "english2": False, "spanish1": True}
    assert sp.birthplace.to_dict() == {"english1": "usa", "english2": "uk", "spanish1": "spain"}
