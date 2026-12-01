"""Camino de costo bigrama suavizado dentro de cada pretoken."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from math import log

from ..bpe import BPE
from .pretokenization import pretokenize

START = -1
END = -2


@dataclass(frozen=True)
class ConditionalPath(BPE):
    pretokenization: str
    counts: dict
    tails: dict
    prior: dict

    @cached_property
    def _index(self):
        by_start = [[] for _ in range(256)]
        for token, piece in enumerate(self.vocabulary):
            by_start[piece[0]].append((piece, token))
        return by_start

    def _cost(self, previous, token):
        mass = 8
        return log(self.tails.get(previous, 0) + mass) - log(
            self.counts.get((previous, token), 0) + mass * self.prior[token])

    def encode_part(self, part):
        paths = [dict() for _ in range(len(part) + 1)]
        paths[0][START] = (0.0, ())
        for offset, byte in enumerate(part):
            for piece, token in self._index[byte]:
                if not part.startswith(piece, offset):
                    continue
                best = min((cost + self._cost(previous, token) + 1.0, path + (token,))
                           for previous, (cost, path) in paths[offset].items())
                paths[offset + len(piece)][token] = best
        return min((cost + self._cost(previous, END), path)
                   for previous, (cost, path) in paths[-1].items())[1]

    def encode(self, text):
        return [token for part in pretokenize(text, self.pretokenization) for token in self.encode_part(part)]


def fit_conditionals(seed, texts):
    """Ajustar con la segmentación inicial y con una reasignación dura."""
    parts = Counter(part for text in texts for part in pretokenize(text, seed.pretokenization))
    encoder = seed
    for _ in range(2):
        counts = Counter()
        tails = Counter()
        arrivals = defaultdict(lambda: 1)
        for part, weight in parts.items():
            path = (START, *encoder.encode_part(part), END)
            for a, b in zip(path, path[1:]):
                counts[a, b] += weight
                tails[a] += weight
                arrivals[b] += weight
        symbols = [*range(len(seed.vocabulary)), END]
        normalization = sum(arrivals[symbol] for symbol in symbols)
        prior = {symbol: arrivals[symbol] / normalization for symbol in symbols}
        encoder = ConditionalPath(seed.vocabulary, (), seed.pretokenization, counts, tails, prior)
    return encoder
