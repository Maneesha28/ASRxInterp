from aes.align.align import align_words, corpus_counts
from aes.align.normalize import normalize_word, split_reference
from aes.decode.common import group_words


def test_normalize():
    assert normalize_word("Hello,") == "hello"
    assert normalize_word("I’m") == "i'm"
    assert normalize_word("'quoted'") == "quoted"
    assert normalize_word("...") == ""
    assert normalize_word("Café") == "café"


def test_split_reference_keeps_raw_forms():
    n, r = split_reference("Philip Steels, etc.")
    assert n == ["philip", "steels", "etc"] and r == ["Philip", "Steels", "etc"]


def test_group_words_space_rule():
    toks = ["ĠThe", "ĠSt", "ee", "le", "'s", ",", "Ġetc", "."]
    spans = group_words(toks, list(range(4, 12)))
    assert spans == [(4, 4), (5, 9), (10, 11)]


def test_alignment_labels_and_deletions():
    a = align_words("the cat sat on a mat".split(), "the bat sat a mat".split())
    assert a.error_type == ["hit", "sub", "hit", "hit", "hit"]
    assert a.label == [1, 0, 1, 1, 1]
    assert a.ref_word[1] == "cat" and a.ref_idx == [0, 1, 2, 4, 5]
    assert a.deletions == [(3, "on", 2)]  # preceded by hypothesis word 2 ("sat")
    b = align_words("hello world".split(), "hello big world".split())
    assert b.error_type == ["hit", "ins", "hit"] and b.ref_idx[1] is None
    tot = corpus_counts([["the", "cat", "sat", "on", "a", "mat"], ["hello", "world"]],
                        [["the", "bat", "sat", "a", "mat"], ["hello", "big", "world"]])
    assert tot == {"hits": 6, "subs": 1, "ins": 1, "dels": 1}


def test_empty_hypothesis_is_all_deletions():
    a = align_words(["a", "b"], [])
    assert a.dels == 2 and a.label == []
