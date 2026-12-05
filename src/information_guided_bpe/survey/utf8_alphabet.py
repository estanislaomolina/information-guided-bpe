"""Reasignar IDs de bytes que no pueden aparecer en texto UTF-8 válido."""

from dataclasses import dataclass

from ..bpe import BPE

UNUSED = frozenset((0xC0, 0xC1, *range(0xF5, 0x100)))


@dataclass(frozen=True)
class Utf8Alphabet(BPE):
    inner: BPE
    remap: tuple[int, ...]

    @classmethod
    def wrap(cls, inner):
        vocabulary = []
        remap = []
        for token, piece in enumerate(inner.vocabulary):
            if token in UNUSED:
                if piece != bytes((token,)):
                    raise ValueError("El alfabeto interno debe empezar por los 256 bytes")
                remap.append(-1)
                continue
            remap.append(len(vocabulary))
            vocabulary.append(piece)
        return cls(tuple(vocabulary), (), inner, tuple(remap))

    def encode(self, text):
        ids = [self.remap[token] for token in self.inner.encode(text)]
        if -1 in ids:
            raise ValueError("El flujo contiene un byte ajeno a UTF-8")
        return ids
