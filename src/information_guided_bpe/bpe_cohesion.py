"""Ablación exploratoria: cohesión predictiva dentro del filtro de ahorro.

Conserva pretokenización, ahorro sin superposición, motor de fusiones y
codificación de BPE. Cambia el objetivo de selección del piloto: no minimiza
CV. La sorpresa del fragmento derecho se compara con contexto vacío y con
el izquierdo como único contexto. Es una señal local y direccional, no la
sorpresa en el contexto documental ni una estimación del beneficio de BPB.
"""

from collections import Counter
from dataclasses import dataclass
import math

from .bpe import BPE, pretokenize
from .bpe_a import count_effective_pairs
from .information import ByteNGram, crossfit_information


def cohesion_gain(model, left: bytes, right: bytes) -> float:
    """[I(right|vacío) − I(right|left)] / len(right), en bits por byte.

    El contexto se reinicia para cada consulta y luego evoluciona byte a byte
    dentro de right. No se decodifican piezas individuales: pueden contener
    bytes UTF-8 incompletos. El modelo aplica su límite de orden habitual.
    Valores negativos se conservan; no hay umbral adicional ni recorte.
    """
    if not isinstance(left, bytes) or not isinstance(right, bytes) or not left or not right:
        raise ValueError("La cohesión requiere dos piezas de bytes no vacías")
    differences = []
    for index, value in enumerate(right):
        prefix = right[:index]
        p_without = model.probability(value, prefix)
        p_with = model.probability(value, left + prefix)
        if not (math.isfinite(p_without) and math.isfinite(p_with) and 0 < p_without <= 1 and 0 < p_with <= 1):
            raise ValueError("Se requieren probabilidades finitas en (0, 1]")
        differences.append(math.log2(p_with) - math.log2(p_without))
    return math.fsum(differences) / len(right)


@dataclass
class CohesionSignal:
    models: tuple[ByteNGram, ByteNGram]
    type_fold_counts: dict[bytes, tuple[int, int]]
    evaluation_model: ByteNGram
    metadata: dict


def crossfit_cohesion(documents, groups, **settings):
    """Reutilizar exactamente la asignación por grupos de la señal original.

    Cada aparición se puntúa con el n-grama de la otra mitad. Se reutiliza el
    cross-fit vigente para no duplicar ni modificar su agrupamiento de copias.
    Ese helper ajusta tres modelos; aquí se reconstruyen los dos de mitades
    que no devuelve. Se registran los cinco ajustes y 3×bytes de entrada a
    esos ajustes, separados de la exposición del Transformer.
    """
    documents, groups = list(documents), list(groups)
    reference = crossfit_information(documents, groups, **settings)
    assignment = {group: fold for fold, members in enumerate(reference.metadata["fold_groups"]) for group in members}
    folds = [assignment[group] for group in groups]
    model_settings = {k: reference.metadata[k] for k in ("order", "mass", "unigram_smoothing")}
    models = tuple(ByteNGram(**model_settings).fit([text for text, fold in zip(documents, folds) if fold == index]) for index in (0, 1))
    counts = [Counter(), Counter()]
    for text, fold in zip(documents, folds):
        counts[fold].update(pretokenize(text))
    types = counts[0].keys() | counts[1].keys()
    metadata = {**reference.metadata,
                "cohesion": "media por ocurrencia de [I(b|vacío)-I(b|a)]/bytes(b), usando el modelo de la otra mitad",
                "ngram_models_fitted": 5,
                "ngram_fit_input_bytes": 3 * sum(len(text.encode("utf-8")) for text in documents)}
    return CohesionSignal(models, {part: (counts[0][part], counts[1][part]) for part in types},
                          reference.evaluation_model, metadata)


def cohesion_statistics(corpus, vocabulary, signal):
    """Contar ahorro global y por mitad, conservando frecuencias de tipos.

    El ahorro de cada candidato se calcula independientemente, sin compartir
    una máscara de solapamiento con otros pares. Ambas mitades deben sumar
    exactamente el peso del tipo en el corpus de entrenamiento.
    """
    savings = Counter()
    by_fold = (Counter(), Counter())
    for ids, weight in corpus.items():
        part = b"".join(vocabulary[i] for i in ids)
        frequencies = signal.type_fold_counts.get(part)
        if frequencies is None or len(frequencies) != 2 or any(type(f) is not int or f < 0 for f in frequencies) or sum(frequencies) != weight:
            raise ValueError("Las frecuencias de mitades no coinciden con el corpus")
        for pair, saved in count_effective_pairs(ids).items():
            savings[pair] += saved * weight
            for fold in (0, 1):
                by_fold[fold][pair] += saved * frequencies[fold]
    return savings, by_fold


@dataclass(frozen=True)
class BPECohesion(BPE):
    cohesion_steps: tuple[dict, ...] = ()
    alpha: float = 0.9

    @classmethod
    def train(cls, texts, num_merges=10, *, alpha=0.9, signal=None, groups=None, **ngram_settings):
        """Maximizar cohesión media entre pares con A(c) >= alpha Amax.

        La media se pondera por ocurrencias fusionables de cada mitad, no por
        una media simple de sus modelos. No se multiplica otra vez por ahorro.
        Empates: mayor ahorro y luego menor par de IDs. En orden 1 toda ganancia
        es cero; el selector se reduce entonces a BPE-A. No se busca alpha aquí.
        """
        if isinstance(texts, str):
            raise TypeError("Pasar una colección de textos")
        if type(num_merges) is not int or num_merges < 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("Se requieren fusiones enteras no negativas y alpha en (0, 1]")
        texts = list(texts)
        if signal is None:
            signal = crossfit_cohesion(texts, groups if groups is not None else list(range(len(texts))), **ngram_settings)
        corpus = Counter(tuple(part) for text in texts for part in pretokenize(text))
        trace, cache = [], {}

        def selector(counts, current, vocabulary):
            savings, folds = cohesion_statistics(current, vocabulary, signal)
            maximum = max(savings.values())
            candidates = sorted(pair for pair, saved in savings.items() if saved >= alpha * maximum)
            scores = {}
            for pair in candidates:
                pieces = (vocabulary[pair[0]], vocabulary[pair[1]])
                terms = []
                for fold in (0, 1):
                    count = folds[fold][pair]
                    if count:
                        key = (fold, *pieces)
                        if key not in cache:
                            cache[key] = cohesion_gain(signal.models[1 - fold], *pieces)
                        terms.append(count * cache[key])
                scores[pair] = math.fsum(terms) / savings[pair]
            pair = min(candidates, key=lambda c: (-scores[c], -savings[c], c))
            trace.append({"pair": pair, "saved": savings[pair], "a_max": maximum,
                          "admissible": len(candidates), "gain_bits_per_byte": scores[pair],
                          "fold_savings": [folds[index][pair] for index in (0, 1)]})
            return pair

        fitted = BPE._train_corpus(corpus, num_merges, selector)
        return cls(fitted.vocabulary, fitted.steps, tuple(trace), alpha)
