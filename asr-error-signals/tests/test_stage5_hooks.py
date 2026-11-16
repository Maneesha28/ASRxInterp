"""E1, E2, E4 on a real Whisper checkpoint with synthetic audio (skipped if the model is unavailable)."""
import numpy as np
import pytest
import soundfile as sf

from conftest import TEST_MODEL


@pytest.fixture(scope="module")
def runner():
    try:
        import torch
        from aes.decode.whisper import WhisperRunner
        return WhisperRunner(TEST_MODEL, torch.device("cpu"), torch.float32, {"language": "en", "task": "transcribe",
                                                                             "max_new_tokens": 20})
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"model {TEST_MODEL} unavailable: {e}")


def _wav(path, f0, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(16000 * 2) / 16000
    x = 0.1 * np.sin(2 * np.pi * f0 * t) + 0.01 * rng.normal(size=t.size)
    sf.write(path, x.astype(np.float32), 16000)
    return {"utt_id": str(path), "audio_path": str(path), "start_s": None, "end_s": None}


def test_patching_ceilings_and_hook_hygiene(runner, tmp_path):
    from aes.patching.engine import PairPatcher
    from aes.patching.hooks import n_hooks
    A, B, P = (_wav(tmp_path / f"{n}.wav", f, i) for i, (n, f) in enumerate([("a", 220), ("b", 330), ("p", 440)]))
    C = runner.prefix + runner.tok.encode(" the cat sat on the mat", add_special_tokens=False) + [runner.eos]
    pat = PairPatcher(runner, None)
    t = 6
    lgA = pat.single_logits(pat.encode(A), C, t)
    c = int(C[t + 1])
    lgB = pat.single_logits(pat.encode(B), C, t)
    b = int(lgB.argmax()) if int(lgB.argmax()) != c else int(lgB.topk(2).indices[1])
    pair = {"pair_id": 0, "t": t, "c_tok": c, "b_tok": b, "k_end": t + 1}
    rows, chk = pat.process(pair, A, B, P, C, C, mode="main", seed=0)
    r = {x["row_kind"]: x for x in rows if x["layer"] == -1}
    assert abs(r["full_ceiling"]["restoration"] - 1) < 1e-3          # E1
    assert abs(r["self_patch"]["restoration"]) < 1e-4                 # E2
    assert chk["e4_maxdiff"] == 0.0 and n_hooks(runner.model) == 0    # E4
    # reverse full ceiling destroys all of A's advantage
    assert abs(r["reverse_full"]["destroyed"] - 1) < 1e-3
