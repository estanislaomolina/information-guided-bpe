"""Adaptador de ByteSpan (Goriely et al., 2025) para el piloto de tokenizadores.

ByteSpan agrupa bytes contiguos predecibles según un modelo de bytes y usa los
tramos más frecuentes como vocabulario. Esta implementación sigue la variante
«medida de sorpresa, restricción combinada, vocabulario por frecuencia» del
artículo (arXiv 2506.18639) y se escribió desde su descripción y la lectura del
repositorio de referencia `codebyzeb/bytespantokenization` (commit 0296da0, sin
licencia declarada: no se copió código).

Diferencias con el original, que hay que declarar al reportar:

- La señal es la sorpresa por byte que entregue el llamador (en el proyecto, el
  modelo de n-gramas de bytes con estimación cruzada), no un Transformer de
  bytes de 57M de parámetros. El artículo admite cualquier medida escalar.
- Solo se implementa el método por frecuencia; no el incremental ni «seeding».
- Un tramo empieza siempre en un byte que no cumple la condición; la referencia
  permite, por un detalle de implementación, que el primer byte de un documento
  quede dentro de un tramo si está bajo el umbral.

Diferencias con BPE, por las que el survey lo deja fuera de los modelos
principales: el vocabulario distingue piezas de inicio de bloque y de
continuación (como WordPiece), la base tiene 767 piezas en vez de 256, y el
texto se codifica por prefijo más largo, no aplicando fusiones.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math

import numpy as np

from .pretokenization import check_scheme, pretokenize

FORMAT = "bytespan_adapter_v1"
_SPACE = 0x20


def base_vocabulary() -> tuple[tuple[bytes, ...], tuple[bool, ...]]:
    """Base de la referencia: cada byte como inicio y como continuación, más espacio+byte como inicio."""
    pieces = [bytes([b]) for b in range(256)] * 2 + [bytes([_SPACE, b]) for b in range(256) if b != _SPACE]
    starts = [True] * 256 + [False] * 256 + [True] * 255
    return tuple(pieces), tuple(starts)


def signal_threshold(occurrence_scores, percentile: float) -> float:
    """Percentil de la señal sobre los valores finitos y no nulos, como en la referencia."""
    if not 0 <= percentile <= 100:
        raise ValueError("Percentil entre 0 y 100")
    values = np.concatenate([np.asarray(s, dtype=np.float64) for s in occurrence_scores])
    values = values[np.isfinite(values) & (values != 0)]
    if not len(values):
        raise ValueError("No hay valores de señal utilizables")
    return float(np.percentile(values, percentile))


def find_spans(data: bytes, scores, part_lengths, threshold: float | None = None) -> list[tuple[int, int, bool]]:
    """Tramos (inicio, fin exclusivo, es_inicio_de_bloque) de un documento.

    Un byte continúa el tramo anterior si su señal baja respecto del byte previo
    (restricción monótona) o, con `threshold`, si queda por debajo de él
    (restricción combinada). Un tramo es un byte que no continúa seguido de todos
    los que sí. Después, como en la referencia: si el tramo empieza en el segundo
    byte de un bloque que abre con espacio, incorpora ese espacio; no cruza
    bloques de pretokenización (se parte en cada frontera); y solo se conservan
    los fragmentos de dos bytes o más, porque los bytes sueltos ya están en la base.
    """
    n = len(data)
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) != n or sum(part_lengths) != n:
        raise ValueError("Se requiere una señal por byte y bloques que cubran el documento")
    if n == 0:
        return []
    boundary = np.zeros(n + 1, dtype=bool)
    boundary[np.cumsum([0] + list(part_lengths))] = True
    continuing = np.zeros(n, dtype=bool)
    continuing[1:] = np.diff(scores) < 0
    if threshold is not None:
        continuing[1:] |= scores[1:] < threshold
    spans = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and continuing[end]:
            end += 1
        if end - start >= 2:
            left = start
            if not boundary[left] and boundary[left - 1] and data[left - 1] == _SPACE:
                left -= 1
            piece = left
            for cut in range(left + 1, end + 1):
                if cut == end or boundary[cut]:
                    if cut - piece >= 2:
                        spans.append((piece, cut, bool(boundary[piece])))
                    piece = cut
        start = end
    return spans


@dataclass(frozen=True)
class ByteSpanTokenizer:
    """Vocabulario ByteSpan con codificación por prefijo más largo dentro de cada bloque.

    `vocabulary[i]` son los bytes de la pieza `i` e `is_start[i]` indica si solo
    puede abrir un bloque. Una misma secuencia de bytes puede aparecer dos veces
    (inicio y continuación). Expone `vocabulary`, `pretokenization` y
    `encode_part`, lo que usan las métricas comunes del piloto.
    """
    vocabulary: tuple[bytes, ...]
    is_start: tuple[bool, ...]
    pretokenization: str = "gpt2"
    metadata: dict = field(default_factory=dict)
    rule: str = "bytespan"

    def __post_init__(self):
        base, base_starts = base_vocabulary()
        if (len(self.vocabulary) != len(self.is_start) or self.vocabulary[:len(base)] != base
                or self.is_start[:len(base)] != base_starts):
            raise ValueError("El vocabulario debe empezar por la base de 767 piezas")
        check_scheme(self.pretokenization)
        tables = ({}, {})
        for index, (piece, start) in enumerate(zip(self.vocabulary, self.is_start)):
            if not piece or piece in tables[start]:
                raise ValueError("Pieza vacía o repetida en la misma posición")
            tables[start][piece] = index
        object.__setattr__(self, "_tables", tables)
        object.__setattr__(self, "_longest", max(len(p) for p in self.vocabulary))

    def encode_part(self, part: bytes) -> tuple[int, ...]:
        ids, position = [], 0
        while position < len(part):
            table = self._tables[position == 0]
            for size in range(min(self._longest, len(part) - position), 0, -1):
                found = table.get(part[position:position + size])
                if found is not None:
                    ids.append(found)
                    position += size
                    break
            else:  # imposible: la base contiene cada byte en ambas posiciones
                raise AssertionError("Byte sin pieza")
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        return [i for part in pretokenize(text, self.pretokenization) for i in self.encode_part(part)]

    def decode(self, ids) -> str:
        return b"".join(self.vocabulary[i] for i in ids).decode("utf-8")

    def to_json(self) -> dict:
        return {"format": FORMAT, "rule": self.rule, "pretokenization": self.pretokenization,
                "vocabulary": [p.hex() for p in self.vocabulary], "is_start": list(self.is_start),
                "metadata": self.metadata}

    @classmethod
    def from_json(cls, value: dict) -> "ByteSpanTokenizer":
        if value.get("format") != FORMAT:
            raise ValueError("Formato de tokenizador ByteSpan no reconocido")
        return cls(tuple(bytes.fromhex(p) for p in value["vocabulary"]), tuple(bool(s) for s in value["is_start"]),
                   value["pretokenization"], value.get("metadata", {}))


def train_bytespan(documents, occurrence_scores, vocab_size: int, *, pretokenization: str = "gpt2",
                   constraint: str = "combined", threshold_percentile: float = 30.0) -> ByteSpanTokenizer:
    """Construir el vocabulario por frecuencia de tramos.

    `occurrence_scores[i]` es la señal por byte del documento `i`. Los tramos se
    ordenan por frecuencia descendente y, en los empates, por primera aparición:
    el resultado es determinista para un orden de documentos dado. Entrenar un
    tamaño mayor y recortarlo con `prefix` equivale a entrenar el menor.
    """
    scheme = check_scheme(pretokenization)
    documents = list(documents)
    base, base_starts = base_vocabulary()
    if vocab_size <= len(base):
        raise ValueError("El vocabulario debe superar la base de 767 piezas")
    if constraint not in ("combined", "monotonic") or len(occurrence_scores) != len(documents):
        raise ValueError("Restricción desconocida o falta la señal de algún documento")
    threshold = signal_threshold(occurrence_scores, threshold_percentile) if constraint == "combined" else None
    counts: Counter = Counter()
    span_tokens = total_bytes = 0
    for text, scores in zip(documents, occurrence_scores):
        data = text.encode("utf-8")
        total_bytes += len(data)
        for start, end, opens in find_spans(data, scores, [len(p) for p in pretokenize(text, scheme)], threshold):
            counts[(opens, data[start:end])] += 1
            span_tokens += 1
    known = set(zip(base_starts, base))
    ranked = [key for key, _ in counts.most_common() if key not in known]
    if len(ranked) < vocab_size - len(base):
        raise ValueError(f"Solo hay {len(ranked)} tramos distintos para {vocab_size - len(base)} lugares")
    chosen = ranked[:vocab_size - len(base)]
    last = counts[chosen[-1]]
    metadata = {"method": "ByteSpan por frecuencia (adaptador)", "constraint": constraint,
                "threshold_percentile": threshold_percentile if threshold is not None else None,
                "threshold": threshold, "unique_spans": len(counts), "span_occurrences": span_tokens,
                "train_bytes": total_bytes, "train_documents": len(documents),
                "minimum_span_count": last, "ties_at_cut": sum(1 for key in ranked if counts[key] == last),
                "span_counts": [counts[key] for key in chosen]}
    return ByteSpanTokenizer(base + tuple(piece for _, piece in chosen),
                             base_starts + tuple(opens for opens, _ in chosen), scheme, metadata)


def prefix(tokenizer: ByteSpanTokenizer, vocab_size: int) -> ByteSpanTokenizer:
    """Mismo tokenizador con las primeras `vocab_size` piezas (los tramos más frecuentes)."""
    base = len(base_vocabulary()[0])
    if not base < vocab_size <= len(tokenizer.vocabulary):
        raise ValueError("Tamaño fuera del vocabulario entrenado")
    counts = tokenizer.metadata.get("span_counts")
    metadata = dict(tokenizer.metadata)
    if counts is not None:
        kept = counts[:vocab_size - base]
        metadata.update(span_counts=kept, minimum_span_count=kept[-1], ties_at_cut=None)
    return ByteSpanTokenizer(tokenizer.vocabulary[:vocab_size], tokenizer.is_start[:vocab_size],
                             tokenizer.pretokenization, metadata)


def used_pieces(tokenizer: ByteSpanTokenizer, documents) -> int:
    """Piezas distintas efectivamente emitidas al codificar `documents` (vocabulario efectivo)."""
    seen: set[int] = set()
    cache: dict[bytes, tuple[int, ...]] = {}
    for text in documents:
        for part in pretokenize(text, tokenizer.pretokenization):
            if part not in cache:
                cache[part] = tokenizer.encode_part(part)
                seen.update(cache[part])
    return len(seen)


def information_cv(values) -> float:
    """CV poblacional de una lista de informaciones por token (control de las métricas comunes)."""
    values = np.asarray(values, dtype=np.float64)
    return float(math.sqrt(max(0.0, values.var() / values.mean() ** 2)))
