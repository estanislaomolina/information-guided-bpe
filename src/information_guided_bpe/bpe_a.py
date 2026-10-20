"""BPE-A: seleccionar la fusión que más posiciones elimina en el paso actual."""

from collections import Counter

from .bpe import BPE, Pair


def count_effective_pairs(tokens: tuple[int, ...]) -> Counter[Pair]:
    """Contar fusiones sin superposición para cada par candidato por separado.

    Cada candidato tiene su propia próxima posición libre. No se descuentan
    ocurrencias de un candidato por competir con otro: solo se fusionará el
    elegido. En `aaaa`, `a+a` cuenta dos veces, en lugar de tres.
    """
    savings: Counter[Pair] = Counter()
    next_free: dict[Pair, int] = {}
    for position, pair in enumerate(zip(tokens, tokens[1:])):
        if position >= next_free.get(pair, 0):
            savings[pair] += 1
            next_free[pair] = position + 2
    return savings


class BPEA(BPE):
    """Compartir entrenamiento, codificación y pretokenización con BPE.

    Cambia únicamente la selección: máximo ahorro efectivo, con desempate
    lexicográfico por IDs. Maximizar el ahorro de un paso no garantiza el
    mínimo global de tokens después de varias fusiones.
    """

    @staticmethod
    def _select_pair(counts: Counter[Pair], corpus: Counter[tuple[int, ...]]) -> Pair:
        savings: Counter[Pair] = Counter()
        for tokens, weight in corpus.items():
            for pair, saved in count_effective_pairs(tokens).items():
                savings[pair] += saved * weight
        return min(counts, key=lambda candidate: (-savings[candidate], candidate))
