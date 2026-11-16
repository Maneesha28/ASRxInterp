"""EdAcc transcripts: drop bracketed tags such as <laugh>, <overlap>, [noise]."""
import re

_TAG = re.compile(r"<[^>]*>|\[[^\]]*\]")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()
