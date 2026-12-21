"""CTC forced alignment: word start and end times from audio plus its known transcript.

A CTC model (wav2vec2-large-960h, already used in the pilot) gives, for every 20 ms frame, the
probability of each letter and of "blank". Forced alignment finds the single most likely path
that spells out the known transcript, letter by letter (Viterbi). Each word's time span is the
span of its letters on that path. No extra packages or downloads are needed.
"""
from __future__ import annotations

import difflib

import numpy as np

FRAME_S = 0.02  # wav2vec2: one output frame per 320 samples at 16 kHz


def ctc_viterbi(logp: np.ndarray, tokens: list[int], blank: int = 0) -> np.ndarray | None:
    """Most likely CTC path spelling `tokens`. logp: [T, V] log-probabilities.
    Returns, for each token, its [first_frame, last_frame], or None if the audio is too short."""
    T, L = logp.shape[0], len(tokens)
    if L == 0:
        return None
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = tokens
    S = len(ext)
    need = L + sum(1 for i in range(1, L) if tokens[i] == tokens[i - 1])
    if T < need:
        return None
    em = logp[:, ext]                                   # [T, S]
    skip = np.zeros(S, bool)                            # s may come from s-2: a letter, unlike the letter before
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    NEG = -1e30
    dp = np.full(S, NEG)
    dp[0], dp[1] = em[0, 0], em[0, 1]
    back = np.zeros((T, S), np.int8)                    # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = dp
        prev1 = np.concatenate([[NEG], dp[:-1]])
        prev2 = np.where(skip, np.concatenate([[NEG, NEG], dp[:-2]]), NEG)
        cand = np.stack([stay, prev1, prev2])
        arg = cand.argmax(0)
        dp = cand[arg, np.arange(S)] + em[t]
        back[t] = arg
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] <= NEG / 2:
        return None
    states = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        s = int(s) - int(back[t, s])  # plain ints: under NumPy 2, int - int8 stays int8 and overflows past 127
    spans = np.full((L, 2), -1, np.int64)
    for t, st in enumerate(states):
        if st % 2 == 1:
            k = st // 2
            if spans[k, 0] < 0:
                spans[k, 0] = t
            spans[k, 1] = t
    return spans if (spans >= 0).all() else None


def word_char_tokens(words: list[str], char2id: dict[str, int], sep: str = "|") -> tuple[list[int], list[tuple[int, int]]] | None:
    """Token ids for 'WORD|WORD|...' and, per word, the index range of its letters.
    Letters outside the model's alphabet are dropped; a word left empty makes the utterance unalignable."""
    toks, ranges = [], []
    for i, w in enumerate(words):
        if i:
            toks.append(char2id[sep])
        ids = [char2id[c] for c in w.upper() if c in char2id and c != sep]
        if not ids:
            return None
        ranges.append((len(toks), len(toks) + len(ids) - 1))
        toks += ids
    return toks, ranges


def word_times(logp: np.ndarray, words: list[str], char2id: dict[str, int], blank: int, duration: float):
    """Per word: start, end (letter span) and cut_start, cut_end (midway into the neighbouring pauses),
    all in seconds. None if the utterance cannot be aligned."""
    tr = word_char_tokens(words, char2id)
    if tr is None:
        return None
    toks, ranges = tr
    spans = ctc_viterbi(logp, toks, blank)
    if spans is None:
        return None
    st = np.array([spans[a, 0] for a, _ in ranges]) * FRAME_S
    en = (np.array([spans[b, 1] for _, b in ranges]) + 1) * FRAME_S
    en = np.minimum(en, duration)
    cs = np.empty_like(st)
    ce = np.empty_like(en)
    for i in range(len(words)):
        cs[i] = max(0.0, st[i] - 0.05) if i == 0 else (en[i - 1] + st[i]) / 2
        ce[i] = min(duration, en[i] + 0.05) if i == len(words) - 1 else (en[i] + st[i + 1]) / 2
    return st, en, cs, ce


def textgrid_word_times(path, ref_norm: list[str]) -> dict[int, tuple[float, float]]:
    """Annotated word times from an L2-ARCTIC TextGrid, keyed by reference word index."""
    from praatio import textgrid

    from .normalize import normalize_word
    tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=False)
    names = {n.lower(): n for n in tg.tierNames}
    wt = tg.getTier(names.get("words", tg.tierNames[0]))
    ann = [(e.label.strip(), e.start, e.end) for e in wt.entries
           if e.label.strip() and e.label.strip().lower() not in {"sil", "sp", "spn", "<sil>"}]
    a_norm = [normalize_word(w) for w, _, _ in ann]
    sm = difflib.SequenceMatcher(a=a_norm, b=ref_norm, autojunk=False)
    out = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            out[blk.b + k] = (ann[blk.a + k][1], ann[blk.a + k][2])
    return out


class CTCAligner:
    def __init__(self, checkpoint: str, device: str = "auto"):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.torch = torch
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        self.processor = Wav2Vec2Processor.from_pretrained(checkpoint)
        self.model = Wav2Vec2ForCTC.from_pretrained(checkpoint).to(self.device).eval()
        vocab = self.processor.tokenizer.get_vocab()
        self.char2id = {k: v for k, v in vocab.items() if len(k) == 1}
        self.blank = self.processor.tokenizer.pad_token_id

    def logp(self, audio: np.ndarray) -> np.ndarray:
        torch = self.torch
        iv = self.processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(self.device)
        with torch.no_grad():
            lg = self.model(iv).logits[0].float()
        return torch.log_softmax(lg, -1).cpu().numpy()

    def align(self, audio: np.ndarray, words: list[str]):
        return word_times(self.logp(audio), words, self.char2id, self.blank, len(audio) / 16000)
