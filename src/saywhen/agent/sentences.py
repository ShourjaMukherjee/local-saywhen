"""Cut streamed text into sentences as early as possible, for text-to-speech."""

import re
from collections.abc import Iterable, Iterator

# The space after the mark is required: in "3.5" there is none, and at the end of a piece
# the next one is not known yet.
BOUNDARY = re.compile(r"""[.!?…]+["'”’)\]]*(?=\s)|\n""")
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "e.g", "i.e", "a.m", "p.m"}


def _ends_sentence(text: str) -> bool:
    if not text.endswith(".") or text.endswith(".."):
        return True
    word = text.split()[-1][:-1].lstrip("(\"'")
    initial = len(word) == 1 and word.isupper() and word != "I"
    list_number = text[:-1].isdigit()
    return not (initial or list_number or word.lower() in ABBREVIATIONS)


class SentenceSplitter:
    def __init__(self):
        self.buffer = ""

    def feed(self, piece: str) -> list[str]:
        self.buffer += piece
        found, start = [], 0
        for match in BOUNDARY.finditer(self.buffer):
            sentence = self.buffer[start : match.end()].strip()
            if sentence and _ends_sentence(sentence):
                found.append(sentence)
                start = match.end()
        self.buffer = self.buffer[start:]
        return found

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer.strip(), ""
        return [rest] if rest else []


def sentences(pieces: Iterable[str]) -> Iterator[str]:
    splitter = SentenceSplitter()
    for piece in pieces:
        yield from splitter.feed(piece)
    yield from splitter.flush()
