"""Qwen2-Audio (optional stretch, run-order step 6, needs human approval).

Not implemented in this iteration. The plan requires greedy generation with the ASR
prompt from the model card and word grouping with Qwen's own tokenizer; the Whisper
runner's `words_of` / `group_words` logic applies unchanged because Qwen also uses a
byte-level BPE with a leading-space marker.
"""


class QwenRunner:
    family = "qwen"

    def __init__(self, *a, **k):
        raise NotImplementedError(
            "Qwen2-Audio is an optional stretch item (run-order step 6) and requires human approval; "
            "it is not implemented yet.")
