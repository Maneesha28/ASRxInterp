"""CORAAL transcription conventions (see the CORAAL user guide).

Removes: (pause 0.52), /unintelligible/ and /RD-.../ redactions, [overlap brackets],
<non-linguistic events>, and inline notes; keeps the words inside [ ] overlap marks.
"""
import re

_PAUSE = re.compile(r"\(pause[^)]*\)", re.I)
_ANGLE = re.compile(r"<[^>]*>")
_SLASH = re.compile(r"/[^/]*/")
_PARENS = re.compile(r"\(\([^)]*\)\)|\([^)]*\)")


def clean(text: str) -> str:
    t = _PAUSE.sub(" ", text)
    t = _ANGLE.sub(" ", t)
    t = _SLASH.sub(" ", t)
    t = _PARENS.sub(" ", t)
    t = t.replace("[", " ").replace("]", " ")
    return re.sub(r"\s+", " ", t).strip()
