"""Muestreo uniforme de segmentaciones de longitud canónica."""

from functools import cache
from random import Random

from .pretokenization import pretokenize


def sampler(tokenizer, seed):
    """Devolver un codificador reproducible para una época aumentada."""
    rng = Random(seed)
    index = [[] for _ in range(256)]
    for token, piece in enumerate(tokenizer.vocabulary):
        index[piece[0]].append((piece, token))

    @cache
    def paths(part):
        canonical = tokenizer.encode_part(part)
        length = len(canonical)
        size = len(part)
        edges = [[(start + len(piece), token) for piece, token in index[byte]
                  if part.startswith(piece, start)] for start, byte in enumerate(part)]
        # counts[r][i] cuenta caminos desde i con r piezas restantes.
        counts = [{size: 1}]
        for remaining in range(1, length + 1):
            previous = counts[-1]
            counts.append({start: count for start in range(size - remaining + 1)
                           if (count := sum(previous.get(end, 0) for end, _ in edges[start]))})
        return length, edges, counts

    def encode(text):
        tokens = []
        for part in pretokenize(text, tokenizer.pretokenization):
            remaining, edges, counts = paths(part)
            start = 0
            while remaining:
                ways = counts[remaining][start]
                draw = rng.randrange(ways) if ways > 1 else 0
                for end, token in edges[start]:
                    count = counts[remaining - 1].get(end, 0)
                    if draw < count:
                        tokens.append(token)
                        start = end
                        break
                    draw -= count
                remaining -= 1
        return tokens

    return encode
