"""Señal de información en bits, independiente de la segmentación BPE.

Decisiones exploratorias: n-gramas de orden 3 sobre bytes UTF-8, unigramas
add-0.5 e interpolación recursiva con masa 16. No es KenLM ni Kneser–Ney;
es una referencia pequeña, explícita y normalizada, sin dependencias externas.
No se seleccionan estos valores con validación ni con test.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random

from .bpe import pretokenize


class ByteNGram:
    """Distribución normalizada sobre los 256 bytes; contexto reiniciado por documento."""

    def __init__(self, order=3, mass=16.0, unigram_smoothing=0.5):
        if not isinstance(order, int) or order < 1 or not math.isfinite(mass) or not math.isfinite(unigram_smoothing) or mass <= 0 or unigram_smoothing <= 0:
            raise ValueError("Orden y suavizados deben ser positivos")
        self.order, self.mass, self.unigram_smoothing = order, mass, unigram_smoothing
        self.counts = defaultdict(Counter)
        self.totals = Counter()
        self.cache = {}

    def fit(self, documents):
        """Reemplazar conteos; no concatenar contextos entre documentos."""
        self.counts.clear()
        self.totals.clear()
        self.cache.clear()
        for text in documents:
            raw = text.encode("utf-8")
            for index, value in enumerate(raw):
                for size in range(min(index, self.order - 1) + 1):
                    context = raw[index - size:index]
                    self.counts[context][value] += 1
                    self.totals[context] += 1
        if not self.totals[b""]:
            raise ValueError("Se requieren bytes de entrenamiento")
        return self

    def probability(self, value: int, history: bytes) -> float:
        """Interpolar con contextos más cortos; un contexto no visto retrocede."""
        if not self.totals[b""]:
            raise ValueError("El modelo debe entrenarse antes de puntuar")
        if not 0 <= value < 256:
            raise ValueError("El objetivo debe ser un byte")
        history = history[-(self.order - 1):] if self.order > 1 else b""
        key = (value, history)
        if key not in self.cache:
            delta = self.unigram_smoothing
            probability = (self.counts[b""].get(value, 0) + delta) / (self.totals[b""] + 256 * delta)
            for size in range(1, len(history) + 1):
                context = history[-size:]
                total = self.totals.get(context, 0)
                if total:
                    probability = (self.counts[context].get(value, 0) + self.mass * probability) / (total + self.mass)
            self.cache[key] = probability
        return self.cache[key]

    def surprise(self, text: str) -> tuple[float, ...]:
        """Una sorpresa por byte; incluye contexto entre bloques de pretokenización."""
        raw = text.encode("utf-8")
        return tuple(-math.log2(self.probability(value, raw[max(0, i - self.order + 1):i])) for i, value in enumerate(raw))


@dataclass
class InformationSignal:
    type_means: dict[bytes, tuple[float, ...]]
    occurrence_scores: list[tuple[float, ...]]
    evaluation_model: ByteNGram
    metadata: dict


def crossfit_information(documents, groups, *, order=3, mass=16.0, unigram_smoothing=0.5, seed=17):
    """Puntuar cada documento con la mitad de grupos opuesta, solo en train.

    Los grupos se balancean por bytes, sin fragmentar un grupo. Copias exactas
    normalizadas de documentos conectan grupos antes de asignar las mitades.
    Luego se promedia por tipo y posición de byte, ponderando ocurrencias de
    ambas mitades juntas (no medias de mitades con el mismo peso).
    Para validación se ajusta otro modelo con todo train, nunca con validación.
    """
    documents, groups = list(documents), list(groups)
    if len(documents) != len(groups) or not documents:
        raise ValueError("Se requiere un grupo por documento")
    parents = {group: group for group in groups}

    def find(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    owners = {}
    for text, group in zip(documents, groups):
        key = " ".join(text.casefold().split())
        if key in owners:
            a, b = sorted((find(group), find(owners[key])))
            parents[b] = a
        owners[key] = group
    sizes = Counter()
    for text, group in zip(documents, groups):
        sizes[find(group)] += len(text.encode("utf-8"))
    if len(sizes) < 2:
        raise ValueError("La estimación cruzada requiere al menos dos grupos independientes")
    ordered = sorted(sizes)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda g: -sizes[g])
    totals = [0, 0]
    assigned = {}
    for group in ordered:
        fold = min(range(2), key=lambda i: (totals[i], i))
        assigned[group] = fold
        totals[fold] += sizes[group]
    folds = [assigned[find(group)] for group in groups]
    settings = dict(order=order, mass=mass, unigram_smoothing=unigram_smoothing)
    models = [ByteNGram(**settings).fit([text for text, fold in zip(documents, folds) if fold == i]) for i in range(2)]
    scores = [models[1 - fold].surprise(text) for text, fold in zip(documents, folds)]
    sums = {}
    counts = Counter()
    for text, values in zip(documents, scores):
        offset = 0
        for part in pretokenize(text):
            if part not in sums:
                sums[part] = [0.0] * len(part)
            for i in range(len(part)):
                sums[part][i] += values[offset + i]
            counts[part] += 1
            offset += len(part)
        if offset != len(values):
            raise AssertionError("La pretokenización no conservó todos los bytes")
    means = {part: tuple(value / counts[part] for value in values) for part, values in sums.items()}
    return InformationSignal(means, scores, ByteNGram(**settings).fit(documents), {
        **settings, "seed": seed, "fold_bytes": totals,
        "fold_groups": [sorted({group for group, fold in zip(groups, folds) if fold == i}) for i in range(2)],
        "fold_documents": [folds.count(i) for i in range(2)],
        "aggregation": "media por tipo y posición de byte, ponderada por ocurrencias de ambas mitades",
        "evaluation": "n-grama ajustado solo con todo train; sorpresas por ocurrencia en validación",
    })


def token_information_metrics(tokenizer, documents, *, model=None, occurrence_scores=None, type_means=None):
    """CV de sumas de sorpresas sobre los spans del tokenizador, sin BOS.

    Pasar `occurrence_scores` para auditar la aproximación en train, `model`
    para validación o `type_means` para la señal aproximada del optimizador.
    S1 debe ser independiente de cómo se segmentan los mismos documentos.
    """
    if sum(x is not None for x in (model, occurrence_scores, type_means)) != 1:
        raise ValueError("Elegir exactamente una fuente de sorpresas")
    documents = list(documents)
    if occurrence_scores is not None and len(occurrence_scores) != len(documents):
        raise ValueError("Falta puntuar documentos")
    total = squared = 0.0
    n = 0
    for index, text in enumerate(documents):
        values = model.surprise(text) if model is not None else occurrence_scores[index] if occurrence_scores is not None else None
        offset = 0
        for part in pretokenize(text):
            scores = type_means[part] if type_means is not None else values[offset:offset + len(part)]
            if len(scores) != len(part):
                raise ValueError("Se requiere una sorpresa por byte")
            local = 0
            for token in tokenizer.encode_part(part):
                size = len(tokenizer.vocabulary[token])
                information = math.fsum(scores[local:local + size])
                total += information
                squared += information * information
                n += 1
                local += size
            offset += len(part)
    if not n or total <= 0:
        raise ValueError("Se requiere información positiva")
    return {"tokens": n, "s1": total, "s2": squared, "cv": math.sqrt(max(0.0, n * squared / total ** 2 - 1))}


def audit_type_approximation(tokenizer, documents, signal, max_documents=16, max_merges=32, seed=17):
    """Comparar P aproximado y por ocurrencia en una muestra fija de train.

    Se auditan los pares realmente aprendidos sobre el estado que deja cada
    fusión. No se usa la muestra para modificar decisiones ni parámetros.
    La media por tipo se obtiene de todo train, no se reajusta a la muestra.
    """
    indices = sorted(random.Random(seed).sample(range(len(documents)), min(max_documents, len(documents))))
    states = []
    for index in indices:
        offset = 0
        for part in pretokenize(documents[index]):
            states.append((tuple(part), signal.occurrence_scores[index][offset:offset + len(part)], signal.type_means[part]))
            offset += len(part)
    rows = []
    for step in tokenizer.steps[:max_merges]:
        exact = approximate = 0.0
        occurrences = 0
        updated = []
        for ids, observed, averaged in states:
            next_ids, next_observed, next_averaged = [], [], []
            position = 0
            while position < len(ids):
                if ids[position:position + 2] == step.pair:
                    exact += observed[position] * observed[position + 1]
                    approximate += averaged[position] * averaged[position + 1]
                    occurrences += 1
                    next_ids.append(step.token_id)
                    next_observed.append(observed[position] + observed[position + 1])
                    next_averaged.append(averaged[position] + averaged[position + 1])
                    position += 2
                else:
                    next_ids.append(ids[position])
                    next_observed.append(observed[position])
                    next_averaged.append(averaged[position])
                    position += 1
            updated.append((tuple(next_ids), tuple(next_observed), tuple(next_averaged)))
        states = updated
        rows.append({"pair": step.pair, "occurrences": occurrences, "p_exact": exact, "p_type_mean": approximate,
                     "relative_error": (approximate - exact) / exact if exact else None})
    return {"documents": indices, "max_merges": max_merges, "rows": rows}
