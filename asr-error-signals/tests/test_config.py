from aes.config import depth_layers, fixed_layers, load_config


def _cfg(tmp_path, text, monkeypatch=None, overrides=None):
    p = tmp_path / "c.yaml"
    p.write_text(text)
    if monkeypatch is not None:
        if overrides is None:
            monkeypatch.delenv("AES_OVERRIDES", raising=False)
        else:
            monkeypatch.setenv("AES_OVERRIDES", overrides)
    return load_config(p)


def test_fixed_depths_and_all_layers(tmp_path, monkeypatch):
    c = _cfg(tmp_path, "model: openai/whisper-large-v3\n", monkeypatch)
    assert fixed_layers(c, 32) == [8, 12, 16, 20, 24, 28, 32]
    c = _cfg(tmp_path, "model: openai/whisper-small\nacts: {all_layers: true}\n", monkeypatch)
    assert fixed_layers(c, 12) == list(range(13))
    assert depth_layers(c, 12) == [3, 5, 6, 8, 9, 11, 12]  # Stage 4 keeps the plan's seven depths


def test_env_overrides_merge_and_are_recorded(tmp_path, monkeypatch):
    c = _cfg(tmp_path, "model: openai/whisper-small\nbatch_size: 32\npatching: {subset: g2}\n", monkeypatch,
             "{batch_size: 64, run_name: x_full, patching: {subset: full}}")
    assert c.batch_size == 64 and c.run_name == "x_full"
    assert c.patching["subset"] == "full" and c.patching["min_gap"] == 1.0  # deep merge keeps defaults
    assert c["overrides_applied"]["batch_size"] == 64
