"""Motor incremental de BPE: las mismas decisiones que `BPE._train_corpus`.

La referencia recorre todo el corpus en cada fusión, lo que limita los
pilotos a vocabularios de cientos de piezas. El survey pide 16K y 32K. Aquí se
mantienen por par la frecuencia adyacente, el ahorro sin superposición A(c) y
el producto P(c), y en cada fusión solo se recalculan los tipos que contienen
el par elegido. Pretokenización, aplicación de fusiones, desempates y
codificación no cambian: el resultado son las mismas clases de siempre.

Reglas disponibles: BPE, BPE-A, información y aleatoria dentro del filtro. La
ablación de cohesión no se incluye.

La información se representa con enteros y una escala común, elegida a partir
de los denominadores binarios exactos de los valores de entrada. Así ningún
valor positivo se redondea a cero y S1, S2 y P se actualizan sin redondeo ni
dependencia del orden de las sumas. La referencia calcula con flotantes:
ante empates a nivel de redondeo podrían elegir pares distintos. El notebook
12 comprueba la equivalencia en casos concretos; no es una garantía universal
de igualdad con la aritmética flotante de la referencia.
"""

from collections import Counter, defaultdict
import heapq
import math
import random
from typing import Iterable

from .bpe import BPE, MergeStep, Pair, pretokenize
from .bpe_a import BPEA
from .bpe_information import BPEInformation
from .bpe_random import BPERandom

RULES = ("bpe", "bpe_a", "information", "random")


class _MaxHeap:
    """Pares ordenados por un valor que cambia; las entradas viejas se descartan al leer."""

    def __init__(self, values: dict[Pair, int]):
        self.values = values
        self.heap = [(-value, pair) for pair, value in values.items()]
        heapq.heapify(self.heap)

    def push(self, pair: Pair) -> None:
        value = self.values.get(pair, 0)
        if value > 0:
            heapq.heappush(self.heap, (-value, pair))

    def _discard_stale(self) -> None:
        while self.heap and self.values.get(self.heap[0][1], 0) != -self.heap[0][0]:
            heapq.heappop(self.heap)

    def top(self) -> Pair:
        """Mayor valor; entre empates, menor par de IDs, como la referencia."""
        self._discard_stale()
        return self.heap[0][1]

    def at_least(self, threshold: float) -> list[Pair]:
        """Pares vigentes con valor >= threshold, sin duplicados."""
        kept = {}
        while True:
            self._discard_stale()
            if not self.heap or -self.heap[0][0] < threshold:
                break
            entry = heapq.heappop(self.heap)
            kept.setdefault(entry[1], entry)
        for entry in kept.values():
            heapq.heappush(self.heap, entry)
        return list(kept)


def _merge_with_information(tokens, information, pair, new_id):
    """Fusionar de izquierda a derecha y sumar la información de cada pieza unida."""
    merged, merged_information = [], []
    position = 0
    while position < len(tokens):
        if position + 1 < len(tokens) and tokens[position] == pair[0] and tokens[position + 1] == pair[1]:
            merged.append(new_id)
            if information is not None:
                merged_information.append(information[position] + information[position + 1])
            position += 2
        else:
            merged.append(tokens[position])
            if information is not None:
                merged_information.append(information[position])
            position += 1
    return merged, merged_information if information is not None else None


def train_incremental(texts: Iterable[str], num_merges: int, rule: str = "bpe", *,
                      alpha: float = 0.9, seed: int = 17,
                      type_means: dict[bytes, tuple[float, ...]] | None = None) -> BPE:
    """Entrenar la regla pedida y devolver la misma clase que su referencia.

    `type_means` es la sorpresa media por tipo y posición de byte, por ejemplo
    `crossfit_information(...).type_means`; solo la usa la regla de información.
    """
    if rule not in RULES:
        raise ValueError(f"Regla desconocida: {rule}; usar una de {RULES}")
    if isinstance(texts, str):
        raise TypeError("Pasar una colección de textos, por ejemplo [texto]")
    if num_merges < 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("Fusiones no negativas y alpha en (0, 1]")
    use_information = rule == "information"
    if use_information and type_means is None:
        raise ValueError("La regla de información requiere type_means")

    corpus = Counter(tuple(part) for text in texts for part in pretokenize(text))
    parts = sorted(corpus)
    words = [list(part) for part in parts]
    weights = [corpus[part] for part in parts]
    information = None
    if use_information:
        information = []
        for part in parts:
            values = type_means[bytes(part)]
            if len(values) != len(part) or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("La señal debe contener valores finitos no negativos por byte")
            information.append(values)
        # Los denominadores de los floats son potencias de dos: el máximo
        # es múltiplo de todos. La conversión conserva cada valor exactamente,
        # incluso subnormales y señales con órdenes de magnitud diferentes.
        scale = max((v.as_integer_ratio()[1] for values in information for v in values), default=1)
        integer_information = []
        for values in information:
            ratios = (v.as_integer_ratio() for v in values)
            integer_information.append([numerator * (scale // denominator)
                                        for numerator, denominator in ratios])
        information = integer_information

    frequency: dict[Pair, int] = {}
    savings: dict[Pair, int] = {}
    products: dict[Pair, int] = {}
    containing: defaultdict[Pair, set[int]] = defaultdict(set)

    def account(index: int, sign: int, touched: set[Pair]) -> None:
        """Sumar (sign=1) o restar (sign=-1) la contribución de un tipo a cada par."""
        tokens, weight = words[index], weights[index] * sign
        values = information[index] if use_information else None
        next_free: dict[Pair, int] = {}
        for position in range(len(tokens) - 1):
            pair = (tokens[position], tokens[position + 1])
            touched.add(pair)
            count = frequency.get(pair, 0) + weight
            if count:
                frequency[pair] = count
            else:
                frequency.pop(pair, None)
                savings.pop(pair, None)
                products.pop(pair, None)
                continue
            if position >= next_free.get(pair, 0):
                next_free[pair] = position + 2
                savings[pair] = savings.get(pair, 0) + weight
                if use_information:
                    products[pair] = products.get(pair, 0) + weight * values[position] * values[position + 1]
            if sign > 0:
                containing[pair].add(index)

    for index in range(len(words)):
        account(index, 1, set())
    n = sum(len(tokens) * weight for tokens, weight in zip(words, weights))
    if use_information:
        s1 = sum(weight * sum(values) for values, weight in zip(information, weights))
        s2 = sum(weight * sum(v * v for v in values) for values, weight in zip(information, weights))
        if s1 <= 0:
            raise ValueError("La información total debe ser positiva")
    heap = _MaxHeap(frequency if rule == "bpe" else savings)
    generator = random.Random(seed)
    vocabulary = [bytes([value]) for value in range(256)]
    steps, trace = [], []

    for _ in range(num_merges):
        if not frequency:
            break
        if rule in ("bpe", "bpe_a"):
            pair = heap.top()
        else:
            maximum = savings[heap.top()]
            admissible = heap.at_least(alpha * maximum)
            if rule == "random":
                pair = generator.choice(sorted(admissible))
            else:
                pair = min(admissible, key=lambda c: ((s2 + 2 * products[c]) * (n - savings[c]), c))
                n_after, s2_after = n - savings[pair], s2 + 2 * products[pair]
                trace.append({
                    "pair": pair, "s1": s1 / scale, "s2_before": s2 / scale ** 2,
                    "s2_after": s2_after / scale ** 2, "n_before": n, "n_after": n_after,
                    "a_max": maximum, "saved": savings[pair], "product": products[pair] / scale ** 2,
                    "admissible": len(admissible),
                    "cv_before": math.sqrt(max(0.0, (n * s2 - s1 * s1) / (s1 * s1))),
                    "cv_after": math.sqrt(max(0.0, (n_after * s2_after - s1 * s1) / (s1 * s1))),
                })
        new_id = len(vocabulary)
        occurrences, saved = frequency[pair], savings[pair]
        if use_information:
            s2 += 2 * products[pair]
        touched: set[Pair] = set()
        # Una fusión elimina todas las ocurrencias del par en cada tipo afectado.
        for index in containing.pop(pair, ()):
            if pair not in zip(words[index], words[index][1:]):
                continue
            account(index, -1, touched)
            values = information[index] if use_information else None
            words[index], merged_values = _merge_with_information(words[index], values, pair, new_id)
            if use_information:
                information[index] = merged_values
            account(index, 1, touched)
        for candidate in touched:
            heap.push(candidate)
        vocabulary.append(vocabulary[pair[0]] + vocabulary[pair[1]])
        steps.append(MergeStep(pair, new_id, occurrences, saved, n, n - saved))
        n -= saved

    vocabulary, steps = tuple(vocabulary), tuple(steps)
    if rule == "bpe":
        return BPE(vocabulary, steps)
    if rule == "bpe_a":
        return BPEA(vocabulary, steps)
    if rule == "random":
        return BPERandom(vocabulary, steps, alpha, seed)
    return BPEInformation(vocabulary, steps, tuple(trace), alpha)
