"""Pretokens contiguos agrupados dentro de cada tramo separado por saltos o tabs."""

from dataclasses import dataclass
import re

from ..bpe import BPE
from .pretokenization import pretokenize

_SECTIONS = re.compile(r"[^\S ]+|(?:[^\s]| )+")
_TRAILING = re.compile(r"'(?:[sdmt]|ll|ve|re) ?|[^\W\d_]+ ?|\d+ ?|(?:[^\s\w]|_)+ ?|\s+")
_CHAR_SWAP = str.maketrans(" \0", "\0 ")
_BYTE_SWAP = bytes.maketrans(b" \0", b"\0 ")


def mapped_blocks(text, max_bytes=48):
    """Intercambiar espacio y NUL para pasar bloques al motor existente."""
    for section in _SECTIONS.findall(text):
        block = bytearray()
        for part in pretokenize(section, "gpt2"):
            if block and len(block) + len(part) > max_bytes:
                yield block.decode().translate(_CHAR_SWAP)
                block.clear()
            block.extend(part)
        if block:
            yield block.decode().translate(_CHAR_SWAP)


def mapped_trailing(text):
    """Dar un espacio ASCII al pretoken anterior y preservar el resto."""
    return (part.translate(_CHAR_SWAP) for part in _TRAILING.findall(text))


@dataclass(frozen=True)
class BoundedPretokens(BPE):
    inner: BPE
    trailing: bool = False

    @classmethod
    def from_inner(cls, inner, *, trailing=False):
        return cls(tuple(piece.translate(_BYTE_SWAP) for piece in inner.vocabulary), (), inner, trailing)

    def encode(self, text):
        mapper = mapped_trailing if self.trailing else mapped_blocks
        return [token for block in mapper(text) for token in self.inner.encode(block)]
