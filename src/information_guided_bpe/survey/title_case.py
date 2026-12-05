"""Codificación reversible de inicial mayúscula ASCII con un marcador."""

from dataclasses import dataclass
import re

from ..bpe import BPE
from .pretokenization import pretokenize

_TITLE = re.compile(rb" ?[A-Z][a-z]+")


def case_parts(text):
    for part in pretokenize(text, "gpt2"):
        marked = _TITLE.fullmatch(part) is not None
        yield marked, part.lower() if marked else part


@dataclass(frozen=True)
class TitleCase(BPE):
    inner: BPE
    adaptive: bool = False

    @classmethod
    def wrap(cls, inner, *, adaptive=False):
        return cls((*inner.vocabulary, b""), (), inner, adaptive)

    def encode(self, text):
        ids = []
        marker = len(self.vocabulary) - 1
        for part in pretokenize(text, "gpt2"):
            if _TITLE.fullmatch(part) is None:
                ids.extend(self.inner.encode_part(part))
                continue
            folded = (marker, *self.inner.encode_part(part.lower()))
            if self.adaptive:
                original = self.inner.encode_part(part)
                if len(original) < len(folded):
                    ids.extend(original)
                    continue
            ids.extend(folded)
        return ids

    def decode(self, token_ids):
        raw = bytearray()
        marked = False
        for token in token_ids:
            piece = self.vocabulary[token]
            if not piece:
                marked = True
                continue
            if marked:
                lead = int(piece.startswith(b" "))
                if lead < len(piece):
                    piece = piece[:lead] + piece[lead:lead + 1].upper() + piece[lead + 1:]
                    marked = False
            raw.extend(piece)
        return raw.decode("utf-8")
