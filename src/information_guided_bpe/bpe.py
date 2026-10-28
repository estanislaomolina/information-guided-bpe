"""BPE educativo sobre bytes, sin dependencias externas.

Recalcula todos los conteos tras cada fusión: prioriza claridad sobre velocidad.
La pretokenización separa bloques de espacios de bloques de otros caracteres.
Es una decisión de esta referencia, no la pretokenización definitiva del experimento.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re
from typing import Iterable

Pair = tuple[int, int]


def pretokenize(text: str) -> list[bytes]:
    """Conservar todos los bytes UTF-8 y evitar fusiones entre bloques."""
    return [part.encode("utf-8") for part in re.findall(r"\s+|\S+", text)]


def _merge(tokens: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    result = []
    position = 0
    while position < len(tokens):
        if tokens[position:position + 2] == pair:
            result.append(new_id)
            position += 2
        else:
            result.append(tokens[position])
            position += 1
    return tuple(result)


@dataclass(frozen=True)
class MergeStep:
    pair: Pair
    token_id: int
    occurrences: int
    tokens_saved: int
    tokens_before: int
    tokens_after: int


@dataclass(frozen=True)
class BPE:
    vocabulary: tuple[bytes, ...]
    steps: tuple[MergeStep, ...]

    @staticmethod
    def _select_pair(counts: Counter[Pair], corpus: Counter[tuple[int, ...]]) -> Pair:
        """Elegir por frecuencia; las variantes pueden cambiar solo esta regla."""
        return min(counts, key=lambda candidate: (-counts[candidate], candidate))

    @classmethod
    def train(cls, texts: Iterable[str], num_merges: int = 10) -> "BPE":
        """Elegir por frecuencia adyacente, incluyendo superposiciones.

        Los tipos repetidos se ponderan por frecuencia. Empates: menor par de
        IDs en orden lexicográfico. Nunca se cruzan bloques ni documentos.
        """
        if num_merges < 0:
            raise ValueError("num_merges debe ser no negativo")
        if isinstance(texts, str):
            raise TypeError("Pasar una colección de textos, por ejemplo [texto]")
        corpus = Counter(tuple(part) for text in texts for part in pretokenize(text))
        return cls._train_corpus(corpus, num_merges)

    @classmethod
    def _train_corpus(cls, corpus, num_merges, selector=None):
        """Motor común: las variantes cambian la selección, no las fusiones.

        Un selector con señal externa recibe además el vocabulario actual.
        Codificación, fronteras, conteos y aplicación sin solapamientos siguen
        siendo los mismos que en la referencia por frecuencia.
        """
        vocabulary = [bytes([value]) for value in range(256)]
        steps = []
        for _ in range(num_merges):
            counts: Counter[Pair] = Counter()
            for tokens, weight in corpus.items():
                for pair in zip(tokens, tokens[1:]):
                    counts[pair] += weight
            if not counts:
                break
            pair = cls._select_pair(counts, corpus) if selector is None else selector(counts, corpus, vocabulary)
            new_id = len(vocabulary)
            before = sum(len(tokens) * weight for tokens, weight in corpus.items())
            updated: Counter[tuple[int, ...]] = Counter()
            for tokens, weight in corpus.items():
                updated[_merge(tokens, pair, new_id)] += weight
            after = sum(len(tokens) * weight for tokens, weight in updated.items())
            vocabulary.append(vocabulary[pair[0]] + vocabulary[pair[1]])
            steps.append(MergeStep(pair, new_id, counts[pair], before - after, before, after))
            corpus = updated
        return cls(tuple(vocabulary), tuple(steps))

    @cached_property
    def _ranks(self) -> dict[Pair, int]:
        return {step.pair: rank for rank, step in enumerate(self.steps)}

    def encode_part(self, part: bytes) -> tuple[int, ...]:
        """Codificar un bloque de pretokenización con las fusiones presentes.

        Equivale a aplicar todas las fusiones en orden de entrenamiento, pero
        solo visita las que aparecen: en cada vuelta aplica la de menor rango
        entre los pares del bloque. Ninguna fusión puede crear un par de rango
        menor, porque todo par que contiene el token nuevo se aprendió después.
        """
        tokens = tuple(part)
        while len(tokens) > 1:
            pair = min(zip(tokens, tokens[1:]), key=lambda p: self._ranks.get(p, len(self.steps)))
            if pair not in self._ranks:
                break
            tokens = _merge(tokens, pair, self.steps[self._ranks[pair]].token_id)
        return tokens

    def encode(self, text: str) -> list[int]:
        """Aplicar las fusiones aprendidas en su orden de entrenamiento."""
        encoded = []
        for part in pretokenize(text):
            encoded.extend(self.encode_part(part))
        return encoded

    def decode(self, token_ids: Iterable[int]) -> str:
        """Reconstruir el texto; las piezas individuales pueden no ser UTF-8."""
        pieces = []
        for token_id in token_ids:
            if not 0 <= token_id < len(self.vocabulary):
                raise ValueError(f"ID fuera del vocabulario: {token_id}")
            pieces.append(self.vocabulary[token_id])
        return b"".join(pieces).decode("utf-8")
