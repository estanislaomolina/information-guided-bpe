"""Categorías de bytes para la hipótesis 4 y agregación del BPB por categoría.

H4: las diferencias se concentran en números, entidades poco frecuentes y
fragmentos en otros idiomas. Cada detector devuelve rangos de bytes [inicio, fin)
dentro del documento; `label_bytes` los vuelca en una etiqueta por byte (el
primer detector que cubre un byte gana). `aggregate_by_category` reparte la
pérdida de cada token entre categorías en proporción a los bytes que cubre, de
modo que los bits y los bytes se conservan exactamente.

Implementados: `numbers` (expresiones regulares, como pide el survey) y
`rare_types` (tipos de pretokenización poco frecuentes en train, la parte de
frecuencia del criterio de "entidades poco frecuentes"). El reconocedor de
entidades y el clasificador de idioma del survey no están disponibles aquí
(sin dependencias externas): se enchufan como cualquier detector, funciones
`texto -> [(inicio_byte, fin_byte)]`; ver `foreign_script` para un ejemplo mínimo.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Callable, Iterable, Sequence

import numpy as np

from .pretokenization import pretokenize

Detector = Callable[[str], Sequence[tuple[int, int]]]

_NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")


def _char_to_byte(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    return offsets


def numbers(text: str) -> list[tuple[int, int]]:
    """Secuencias numéricas: 2026, 3,14, 12:30, 10/11/2026."""
    offsets = _char_to_byte(text)
    return [(offsets[m.start()], offsets[m.end()]) for m in _NUMBER.finditer(text)]


def rare_types(train_counts: Counter, max_count: int, scheme: str = "whitespace") -> Detector:
    """Bloques de pretokenización con frecuencia en train <= `max_count`.

    `train_counts` cuenta bloques (bytes) de train con el mismo esquema. Se
    ignoran los bloques de solo espacios y los puramente numéricos (ya van en `numbers`).

    Advertencia para comparar tokenizadores: las categorías dependen del
    esquema con que se definen (con `gpt2` el bloque es " palabra", con
    `whitespace` es "palabra"), así que etiquetar con el esquema de cada
    tokenizador cambia qué bytes son "raros" y vuelve incomparables las
    categorías. Etiquetar una sola vez, con un esquema fijo, y reutilizar las
    etiquetas para todos los tokenizadores (los bytes del texto son los mismos).
    """
    def detector(text: str) -> list[tuple[int, int]]:
        spans, offset = [], 0
        for part in pretokenize(text, scheme):
            stripped = part.strip()
            if stripped and not stripped.isdigit() and train_counts.get(part, 0) <= max_count:
                spans.append((offset, offset + len(part)))
            offset += len(part)
        return spans
    return detector


def foreign_script(text: str) -> list[tuple[int, int]]:
    """Ejemplo mínimo de detector de "otro idioma": letras fuera de los alfabetos latinos."""
    offsets = _char_to_byte(text)
    return [(offsets[i], offsets[i + 1]) for i, c in enumerate(text)
            if c.isalpha() and ord(c) > 0x024F]


def label_bytes(text: str, detectors: dict[str, Detector]) -> np.ndarray:
    """Una etiqueta por byte: 0 = otro, k = k-ésimo detector (el primero que cubre gana)."""
    labels = np.zeros(len(text.encode("utf-8")), dtype=np.int16)
    for k, detector in enumerate(detectors.values(), start=1):
        for start, end in detector(text):
            if not 0 <= start <= end <= len(labels):
                raise ValueError("Detector H4 devolvió un rango fuera del texto")
            if start == end:
                raise ValueError("Detector H4 devolvió un rango vacío")
            segment = labels[start:end]
            segment[segment == 0] = k
    return labels


def h4_detectors(*, named_entities: Detector | None = None,
                 rare_entities: Detector | None = None,
                 foreign_scripts: Detector | None = None,
                 numbers_detector: Detector = numbers) -> dict[str, Detector]:
    """Construir el conjunto H4 en la prioridad fijada antes de evaluar.

    Los detectores externos se pasan ya adaptados y pueden abstenerse.
    Los nombres ausentes no producen categorías: no inventan entidades ni idiomas.
    """
    detectors = {"numbers": numbers_detector}
    if named_entities is not None:
        detectors["named_entities"] = named_entities
    if rare_entities is not None:
        detectors["rare_entities"] = rare_entities
    if foreign_scripts is not None:
        detectors["foreign_scripts"] = foreign_scripts
    return detectors


def label_h4_bytes(text: str, **detectors: Detector) -> np.ndarray:
    """Etiquetar H4 con prioridad declarada y rangos UTF-8 conservados."""
    return label_bytes(text, h4_detectors(**detectors))


def aggregate_by_category(records: dict[str, np.ndarray], labels: Sequence[np.ndarray],
                          names: Iterable[str]) -> dict[str, dict]:
    """Bits, bytes y BPB por categoría, con la pérdida de cada token repartida por bytes.

    `labels[d]` son las etiquetas por byte del documento d. Un token que cruza
    categorías aporta a cada una la parte de su pérdida proporcional a sus
    bytes en ella (alternativa más gruesa: asignarlo a la categoría de su primer
    byte). Se verifica que los totales coincidan con los de los registros.
    """
    names = ["other", *names]
    doc, start, end, bits = records["doc"], records["byte_start"], records["byte_end"], records["loss_bits"]
    totals_bits = np.zeros(len(names))
    totals_bytes = np.zeros(len(names), dtype=np.int64)
    for d in np.unique(doc):
        rows = np.flatnonzero(doc == d)
        label = labels[d]
        s, e = start[rows], end[rows]
        width = e - s
        for k in range(len(names)):
            prefix = np.r_[0, np.cumsum(label == k)]
            inside = prefix[e] - prefix[s]
            totals_bytes[k] += inside.sum()
            totals_bits[k] += (bits[rows] * inside / width).sum()
    if int(totals_bytes.sum()) != int((end - start).sum()) or not np.isclose(totals_bits.sum(), bits.sum(), rtol=1e-9):
        raise AssertionError("La agregación por categoría no conserva bytes y bits")
    return {name: {"bytes": int(b), "bits": float(t), "bpb": float(t / b) if b else None}
            for name, b, t in zip(names, totals_bytes, totals_bits)}
