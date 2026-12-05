"""Adaptación byte-level de MinGram dentro de los pretokens del proyecto."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from math import log

from ..bpe import BPE
from .pretokenization import pretokenize


@dataclass(frozen=True)
class MinimumPath(BPE):
    scores: tuple[int, ...]
    pretokenization: str

    @cached_property
    def _index(self):
        by_start = [[] for _ in range(256)]
        for token, piece in enumerate(self.vocabulary):
            by_start[piece[0]].append((piece, token))
        return by_start

    def encode_part(self, part, excluded=None):
        size = len(part)
        costs = [(0, 0.0)] * (size + 1)
        choices = [0] * size
        for start in range(size - 1, -1, -1):
            best = (size + 1, 0.0, 0, 0)
            for piece, token in self._index[part[start]]:
                if token != excluded and part.startswith(piece, start):
                    count, loss = costs[start + len(piece)]
                    candidate = (count + 1, loss + self._loss[token], -len(piece), token)
                    best = min(best, candidate)
            costs[start], choices[start] = best[:2], best[-1]
        tokens = []
        start = 0
        while start < size:
            token = choices[start]
            tokens.append(token)
            start += len(self.vocabulary[token])
        return tuple(tokens)

    @cached_property
    def _loss(self):
        return tuple(-log(max(1, count)) for count in self.scores)

    def encode(self, text):
        return [token for part in pretokenize(text, self.pretokenization) for token in self.encode_part(part)]


def refine(seed, texts, target, *, iterations=2, replacement=False):
    """Asignaciones duras y poda de una pasada, conservando los 256 bytes."""
    parts = Counter(part for text in texts for part in pretokenize(text, seed.pretokenization))
    counts = Counter()
    for part, weight in parts.items():
        for token in seed.encode_part(part):
            counts[token] += weight
    for _ in range(iterations):
        encoder = MinimumPath(seed.vocabulary, (), tuple(counts[t] for t in range(len(seed.vocabulary))),
                              seed.pretokenization)
        counts = Counter()
        for part, weight in parts.items():
            for token in encoder.encode_part(part):
                counts[token] += weight
    importance = counts
    if replacement:
        # Estimar los bits adicionales al sustituir solamente esta pieza por
        # su mejor camino alternativo, con el mismo modelo de frecuencias.
        encoder = MinimumPath(seed.vocabulary, (), tuple(counts[t] for t in range(len(seed.vocabulary))),
                              seed.pretokenization)
        normalization = log(sum(max(1, count) for count in encoder.scores))
        importance = {}
        for token, piece in enumerate(seed.vocabulary[256:], start=256):
            alternative = encoder.encode_part(piece, excluded=token)
            excess = (len(alternative) - 1) * normalization
            excess += sum(encoder._loss[t] for t in alternative) - encoder._loss[token]
            importance[token] = counts[token] * max(0, excess)
    selected = sorted(range(256, len(seed.vocabulary)), key=lambda t: (-importance[t], t))[:target - 256]
    ids = [*range(256), *sorted(selected)]
    return MinimumPath(tuple(seed.vocabulary[t] for t in ids), (), tuple(counts[t] for t in ids),
                       seed.pretokenization)


def substring_seed(texts, learned, scheme="gpt2", *, ranking_weights=None):
    """Proponer subcadenas por ahorro aislado, sin un orden de fusiones."""
    parts = Counter(part for text in texts for part in pretokenize(text, scheme))
    counts = Counter()
    savings = Counter()
    for part, weight in parts.items():
        for width in range(1, min(12, len(part)) + 1):
            candidates = {part[start:start + width] for start in range(len(part) - width + 1)}
            for piece in candidates:
                occurrences = part.count(piece)
                counts[piece] += occurrences * weight
                if width > 1:
                    mass = weight if ranking_weights is None else ranking_weights[part]
                    savings[piece] += (width - 1) * occurrences * mass
    selected = sorted(savings, key=lambda piece: (-savings[piece], piece))[:learned]
    vocabulary = tuple(bytes((byte,)) for byte in range(256)) + tuple(selected)
    return MinimumPath(vocabulary, (), tuple(counts[piece] for piece in vocabulary), scheme)


def prune_substrings(seed, texts, target):
    """Reestimar frecuencias y podar una fracción de piezas en cada pasada."""
    parts = Counter(part for text in texts for part in pretokenize(text, seed.pretokenization))
    encoder = seed
    while len(encoder.vocabulary) > target:
        counts = Counter()
        for part, weight in parts.items():
            for token in encoder.encode_part(part):
                counts[token] += weight
        learned = len(encoder.vocabulary) - 256
        keep = max(target - 256, learned * 3 // 4)
        selected = sorted(range(256, len(encoder.vocabulary)),
                          key=lambda token: (-counts[token], token))[:keep]
        ids = [*range(256), *sorted(selected)]
        encoder = MinimumPath(tuple(encoder.vocabulary[t] for t in ids), (),
                              tuple(counts[t] for t in ids), seed.pretokenization)
    return encoder
