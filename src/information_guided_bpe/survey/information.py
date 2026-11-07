"""Señal de información y métricas por token para cualquier pretokenización.

`information.crossfit_information` y `information.token_information_metrics`
usan siempre la pretokenización `whitespace`. Estas versiones añaden el
esquema sin modificarlas: la estimación cruzada se reutiliza tal cual (mitades,
n-gramas y sorpresas por ocurrencia no dependen del esquema) y solo se vuelve
a agregar la media por tipo y posición de byte con los bloques del esquema.
Con `whitespace` devuelven exactamente lo mismo que las originales.
"""

from __future__ import annotations

from dataclasses import replace
import math

from ..information import InformationSignal, crossfit_information as _crossfit
from .pretokenization import check_scheme, pretokenize


def type_means_from_scores(documents, occurrence_scores, scheme: str) -> dict[bytes, tuple[float, ...]]:
    """Media de la sorpresa por tipo y posición de byte, ponderada por ocurrencias.

    Mismo orden de sumas que la referencia, para reproducirla bit a bit.
    """
    sums: dict[bytes, list[float]] = {}
    counts: dict[bytes, int] = {}
    for text, values in zip(documents, occurrence_scores):
        offset = 0
        for part in pretokenize(text, scheme):
            if part not in sums:
                sums[part] = [0.0] * len(part)
                counts[part] = 0
            for i in range(len(part)):
                sums[part][i] += values[offset + i]
            counts[part] += 1
            offset += len(part)
        if offset != len(values):
            raise AssertionError("La pretokenización no conservó todos los bytes")
    return {part: tuple(value / counts[part] for value in values) for part, values in sums.items()}


def crossfit_information(documents, groups, *, pretokenization: str = "whitespace", **settings) -> InformationSignal:
    """Como `information.crossfit_information`, con el esquema de pretokenización elegido."""
    scheme = check_scheme(pretokenization)
    documents = list(documents)
    signal = _crossfit(documents, groups, **settings)
    if scheme == "whitespace":
        return signal
    return replace(signal, type_means=type_means_from_scores(documents, signal.occurrence_scores, scheme),
                   metadata={**signal.metadata, "pretokenization": scheme})


def token_information_metrics(tokenizer, documents, *, model=None, occurrence_scores=None, type_means=None,
                              pretokenization: str | None = None) -> dict:
    """CV de la información por token (hipótesis 1) con el esquema del tokenizador."""
    if sum(x is not None for x in (model, occurrence_scores, type_means)) != 1:
        raise ValueError("Elegir exactamente una fuente de sorpresas")
    scheme = check_scheme(pretokenization or getattr(tokenizer, "pretokenization", "whitespace"))
    documents = list(documents)
    if occurrence_scores is not None and len(occurrence_scores) != len(documents):
        raise ValueError("Falta puntuar documentos")
    total = squared = 0.0
    n = 0
    for index, text in enumerate(documents):
        values = model.surprise(text) if model is not None else occurrence_scores[index] if occurrence_scores is not None else None
        offset = 0
        for part in pretokenize(text, scheme):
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
