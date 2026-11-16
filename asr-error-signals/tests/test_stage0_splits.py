import pandas as pd
import pytest

from aes.data.builders import CMU_SPLIT, L2ARCTIC_SPEAKERS, l2arctic_dev_speakers
from aes.data.manifest import validate


def test_l2arctic_one_female_one_male_per_l1_in_development():
    dev = l2arctic_dev_speakers(13)
    by = {}
    for s in dev:
        l1, g = L2ARCTIC_SPEAKERS[s]
        by.setdefault(l1, []).append(g)
    assert len(by) == 6
    assert all(sorted(v) == ["F", "M"] for v in by.values())


def test_cmu_split_matches_plan():
    assert {k for k, v in CMU_SPLIT.items() if v == "development"} == {"bdl", "clb"}
    assert {k for k, v in CMU_SPLIT.items() if v == "confirmation"} == {"rms", "slt"}


def test_validate_rejects_speaker_in_two_splits():
    df = pd.DataFrame({"utt_id": ["a", "b"], "speaker_id": ["s", "s"], "split": ["development", "confirmation"],
                       "ref_text": ["x", "y"]})
    with pytest.raises(AssertionError):
        validate(df)
