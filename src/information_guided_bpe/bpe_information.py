"""Selección local por CV de información con filtro de ahorro del survey."""

from collections import Counter
from dataclasses import dataclass
import math

from .bpe import BPE, pretokenize
from .information import crossfit_information


def candidate_statistics(corpus, vocabulary, type_information, cache=None):
    """Calcular n, S1, S2, A y P sobre ocurrencias fusionables independientes.

    Un mismo ID puede tener información distinta según tipo y posición.
    Cada candidato mantiene su propio límite de no superposición. P se pondera
    por frecuencia del tipo, igual que A. Una caché opcional por estado de tipo
    evita recalcular spans que no cambiaron. Debe pertenecer a un único
    entrenamiento/señal; se eliminan estados antiguos para acotar memoria.
    El orden de sumas y contribuciones se conserva respecto de la referencia.
    """
    savings = Counter()
    products = Counter()
    n = 0
    s1_terms, s2_terms = [], []
    if cache is not None:
        for tokens in list(cache):
            if tokens not in corpus:
                del cache[tokens]
    for tokens, weight in sorted(corpus.items()):
        cached = cache.get(tokens) if cache is not None else None
        if cached is None:
            part = b"".join(vocabulary[token] for token in tokens)
            values = type_information[part]
            offset = 0
            infos = []
            for token in tokens:
                size = len(vocabulary[token])
                infos.append(math.fsum(values[offset:offset + size]))
                offset += size
            if len(values) != offset:
                raise ValueError("Se requiere una sorpresa por byte del tipo")
            contributions = []
            next_free = {}
            for i, pair in enumerate(zip(tokens, tokens[1:])):
                if i >= next_free.get(pair, 0):
                    contributions.append((pair, infos[i] * infos[i + 1]))
                    next_free[pair] = i + 2
            cached = (math.fsum(infos), math.fsum(x * x for x in infos), contributions)
            if cache is not None:
                cache[tokens] = cached
        local_s1, local_s2, contributions = cached
        n += len(tokens) * weight
        s1_terms.append(local_s1 * weight)
        s2_terms.append(local_s2 * weight)
        for pair, product in contributions:
            savings[pair] += weight
            products[pair] += product * weight
    return n, math.fsum(s1_terms), math.fsum(s2_terms), savings, products


def choose_information_pair(n, s2, savings, products, alpha):
    """Minimizar (S2+2P)(n-A); desempatar lexicográficamente por IDs."""
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha debe pertenecer a (0, 1]")
    maximum = max(savings.values())
    admissible = [pair for pair, saved in savings.items() if saved >= alpha * maximum]
    return min(admissible, key=lambda pair: ((s2 + 2 * products[pair]) * (n - savings[pair]), pair))


@dataclass(frozen=True)
class BPEInformation(BPE):
    information_steps: tuple[dict, ...] = ()
    alpha: float = 0.9

    @classmethod
    def train(cls, texts, num_merges=10, *, alpha=0.9, signal=None, groups=None, **ngram_settings):
        """Usar el motor BPE común y conservar sus reglas de codificación.

        Si falta señal, estimarla por mitades de grupos de train. La aplicación
        del experimento pasa los grupos originales; grupos por documento solo
        sirven para ejemplos independientes. alpha=0.9 es exploratorio.
        """
        if isinstance(texts, str):
            raise TypeError("Pasar una colección de textos")
        if num_merges < 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("Fusiones no negativas y alpha en (0,1]")
        texts = list(texts)
        if signal is None:
            signal = crossfit_information(texts, groups if groups is not None else list(range(len(texts))), **ngram_settings)
        means = signal.type_means
        corpus = Counter(tuple(part) for text in texts for part in pretokenize(text))
        for part in corpus:
            values = means[bytes(part)]
            if len(values) != len(part) or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("La señal debe contener valores finitos no negativos por byte")
        trace = []
        statistics_cache = {}

        def selector(counts, current, vocabulary):
            n, s1, s2, savings, products = candidate_statistics(current, vocabulary, means, statistics_cache)
            if s1 <= 0:
                raise ValueError("La información total debe ser positiva")
            pair = choose_information_pair(n, s2, savings, products, alpha)
            maximum = max(savings.values())
            n_after = n - savings[pair]
            s2_after = s2 + 2 * products[pair]
            trace.append({
                "pair": pair, "s1": s1, "s2_before": s2, "s2_after": s2_after,
                "n_before": n, "n_after": n_after, "a_max": max(savings.values()),
                "saved": savings[pair], "product": products[pair],
                "admissible": sum(a >= alpha * maximum for a in savings.values()),
                "cv_before": math.sqrt(max(0.0, n * s2 / s1 ** 2 - 1)),
                "cv_after": math.sqrt(max(0.0, n_after * s2_after / s1 ** 2 - 1)),
            })
            return pair

        result = BPE._train_corpus(corpus, num_merges, selector)
        return cls(result.vocabulary, result.steps, tuple(trace), alpha)
