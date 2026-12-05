"""Fusiones entre pretokens completos sobre un vocabulario subword fijo."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import chain

from ..bpe import BPE, MergeStep, _merge
from .pretokenization import pretokenize
from .tokenizers import SurveyBPE


def _parts(base, text, encode_part):
    """Marcar con IDs negativos las piezas de pretokens incompletos."""
    for part in pretokenize(text, base.pretokenization):
        ids = encode_part(part)
        if len(ids) == 1:
            yield ids[0]
        else:
            yield from (-token - 2 for token in ids)


@dataclass(frozen=True)
class LateSupermerges(BPE):
    base: SurveyBPE

    def encode(self, text: str) -> list[int]:
        result = []
        run = []
        for item in chain(_parts(self.base, text, self.base.encode_part), (-1,)):
            if item < 0:
                tokens = tuple(run)
                while len(tokens) > 1:
                    rank = min((self._ranks.get(pair, len(self.steps)) for pair in zip(tokens, tokens[1:])))
                    if rank == len(self.steps):
                        break
                    step = self.steps[rank]
                    tokens = _merge(tokens, step.pair, step.token_id)
                result.extend(tokens)
                run.clear()
                if item != -1:
                    result.append(-item - 2)
            else:
                run.append(item)
        return result


def extend(base: SurveyBPE, documents, merges: int) -> LateSupermerges:
    """Reservar IDs para fusiones tardías por ahorro efectivo sin solapar."""
    encode_part = cache(base.encode_part)
    corpus = Counter(tuple(_parts(base, text, encode_part)) for text in documents)
    vocabulary = list(base.vocabulary)
    seen = set(vocabulary)
    steps = []
    for _ in range(merges):
        occurrences = Counter()
        savings = Counter()
        before = 0
        for sequence, weight in corpus.items():
            before += len(sequence) * weight
            last_equal = -2
            for position, pair in enumerate(zip(sequence, sequence[1:])):
                if min(pair) < 0:
                    continue
                occurrences[pair] += weight
                if pair[0] != pair[1] or position > last_equal + 1:
                    savings[pair] += weight
                    if pair[0] == pair[1]:
                        last_equal = position
        candidates = (pair for pair in savings if vocabulary[pair[0]] + vocabulary[pair[1]] not in seen)
        pair = min(candidates, key=lambda pair: (-savings[pair], pair), default=None)
        if pair is None:
            raise ValueError("El corpus no alcanza para llenar el vocabulario tardío")
        piece = vocabulary[pair[0]] + vocabulary[pair[1]]
        token_id = len(vocabulary)
        vocabulary.append(piece)
        seen.add(piece)
        updated = Counter()
        for sequence, weight in corpus.items():
            updated[_merge(sequence, pair, token_id)] += weight
        corpus = updated
        steps.append(MergeStep(pair, token_id, occurrences[pair], savings[pair], before, before - savings[pair]))
    return LateSupermerges(tuple(vocabulary), tuple(steps), base)
