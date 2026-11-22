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

Para T3 de H4, `h4_detector_set` arma los detectores reales en el orden de
prioridad congelado y rechaza detectores no validados; `delta_bpb_by_category`
descompone el ΔBPB total en contribuciones por categoría que lo reconstruyen
exactamente, y `t3_seed_summary` las resume por semilla emparejada.
"""

from __future__ import annotations

from collections import Counter
import hashlib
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
            segment = labels[start:end]
            segment[segment == 0] = k
    return labels


def aggregate_by_category(records: dict[str, np.ndarray], labels: Sequence[np.ndarray],
                          names: Iterable[str]) -> dict[str, dict]:
    """Bits, bytes y BPB por categoría, con la pérdida de cada token repartida por bytes.

    `labels[d]` son las etiquetas por byte del documento d. Un token que cruza
    categorías aporta a cada una la parte de su pérdida proporcional a sus
    bytes en ella (alternativa más gruesa: asignarlo a la categoría de su primer
    byte). Se verifica que los totales coincidan con los de los registros.

    Cada categoría lleva además `byte_fingerprint`: un SHA-256 de qué bytes
    cubiertos por los registros (documento y posición) tienen esa etiqueta. Dos
    reglas sobre los mismos documentos y etiquetas dan la misma huella aunque
    segmenten distinto; si se intercambian etiquetas o documentos con los mismos
    conteos, la huella cambia. `delta_bpb_by_category` la compara.
    """
    names = ["other", *names]
    fingerprints = [hashlib.sha256() for _ in names]
    doc, start, end, bits = records["doc"], records["byte_start"], records["byte_end"], records["loss_bits"]
    totals_bits = np.zeros(len(names))
    totals_bytes = np.zeros(len(names), dtype=np.int64)
    for d in np.unique(doc):
        rows = np.flatnonzero(doc == d)
        label = labels[d]
        s, e = start[rows], end[rows]
        width = e - s
        covered = np.zeros(len(label), dtype=bool)
        for a, b in zip(s, e):
            covered[a:b] = True
        for k in range(len(names)):
            prefix = np.r_[0, np.cumsum(label == k)]
            inside = prefix[e] - prefix[s]
            totals_bytes[k] += inside.sum()
            totals_bits[k] += (bits[rows] * inside / width).sum()
            positions = np.flatnonzero(covered & (label == k)).astype(np.int64)
            if positions.size:
                fingerprints[k].update(np.int64(d).tobytes() + np.int64(positions.size).tobytes())
                fingerprints[k].update(positions.tobytes())
    if int(totals_bytes.sum()) != int((end - start).sum()) or not np.isclose(totals_bits.sum(), bits.sum(), rtol=1e-9):
        raise AssertionError("La agregación por categoría no conserva bytes y bits")
    return {name: {"bytes": int(b), "bits": float(t), "bpb": float(t / b) if b else None,
                   "byte_fingerprint": f.hexdigest()}
            for name, b, t, f in zip(names, totals_bytes, totals_bits, fingerprints)}


# ---------------------------------------------------------------------------
# Procedimiento T3 para H4 (#32): detectores en orden congelado y ΔBPB por
# categoría. No abre test ni ejecuta modelos; recibe registros por token ya
# medidos sobre el split autorizado.
# ---------------------------------------------------------------------------

H4_CATEGORIES = ("numbers", "rare_entities", "foreign_language")
_H4_ACCEPTED = "detectors_accepted_after_independent_development_validation"


def h4_detector_set(config: dict, *, rare_entities: Detector, foreign_language: Detector,
                    allow_unvalidated: bool = False) -> dict[str, Detector]:
    """Detectores de H4 en el orden de prioridad de `configs/h4_models_preparation_v1.json`.

    El orden decide qué categoría gana en un byte cubierto por varias (por
    ejemplo, un número dentro de una entidad queda en `numbers`) y debe ser el
    mismo para todos los tokenizadores. Se toma del config para no duplicarlo.
    Fuera de fixtures (`allow_unvalidated=True`) se exige que el config declare
    detectores aceptados tras la validación independiente de desarrollo: hoy
    #32 no la tiene, por lo que este procedimiento no puede usarse para T3 real.
    """
    priority = list(config["priority"])
    if priority[-1:] != ["other"] or sorted(priority[:-1]) != sorted(H4_CATEGORIES):
        raise ValueError("La prioridad debe ordenar números, entidades raras e idioma y terminar en other")
    if not allow_unvalidated and config.get("status") != _H4_ACCEPTED:
        raise ValueError("Detectores H4 sin validación independiente aceptada: estado " + str(config.get("status")))
    available = {"numbers": numbers, "rare_entities": rare_entities, "foreign_language": foreign_language}
    return {name: available[name] for name in priority[:-1]}


def delta_bpb_by_category(base: dict[str, dict], variant: dict[str, dict]) -> dict:
    """Descomponer ΔBPB = BPB(variante) − BPB(base) en contribuciones por categoría.

    `base` y `variant` son salidas de `aggregate_by_category` sobre los mismos
    documentos y las mismas etiquetas por byte. Como las etiquetas dependen solo
    del texto, cada categoría debe tener exactamente los mismos bytes en ambas
    reglas; si no, se mezclaron documentos o etiquetas y se rechaza. No alcanza
    con igualar conteos: con etiquetas intercambiadas entre bytes los conteos
    coinciden y el reparto sería falso, por eso se exige también la misma
    `byte_fingerprint` (identidad de documento y posición de cada byte).

    Con B bytes totales, la contribución de la categoría c es
    (bits_c^var − bits_c^base) / B = (B_c / B) · ΔBPB_c, y su suma reproduce
    el ΔBPB total exactamente. Repartir la pérdida de un token entre sus bytes
    es una atribución proporcional, no la sorpresa observada de cada byte.
    """
    if list(base) != list(variant):
        raise ValueError("Las categorías difieren entre reglas")
    for name in base:
        if base[name]["bytes"] != variant[name]["bytes"]:
            raise ValueError(f"Bytes distintos en la categoría {name}: etiquetas o documentos no comunes")
        fingerprint = base[name].get("byte_fingerprint")
        if fingerprint is None or variant[name].get("byte_fingerprint") is None:
            raise ValueError(f"Falta byte_fingerprint en la categoría {name}: usar aggregate_by_category")
        if fingerprint != variant[name]["byte_fingerprint"]:
            raise ValueError(f"Mismos conteos pero otros bytes en la categoría {name}: etiquetas o documentos no comunes")
    total_bytes = sum(v["bytes"] for v in base.values())
    if total_bytes <= 0:
        raise ValueError("Sin bytes para comparar")
    bits_base = sum(v["bits"] for v in base.values())
    bits_variant = sum(v["bits"] for v in variant.values())
    total = {"bytes": total_bytes, "bpb_base": bits_base / total_bytes,
             "bpb_variant": bits_variant / total_bytes, "delta_bpb": (bits_variant - bits_base) / total_bytes}
    rows = []
    for name in base:
        b, v, nbytes = base[name], variant[name], base[name]["bytes"]
        rows.append({"category": name, "bytes": nbytes, "byte_share": nbytes / total_bytes,
                     "byte_fingerprint": b["byte_fingerprint"],
                     "bits_base": b["bits"], "bits_variant": v["bits"],
                     "bpb_base": b["bpb"], "bpb_variant": v["bpb"],
                     "delta_bpb": None if not nbytes else v["bpb"] - b["bpb"],
                     "contribution": (v["bits"] - b["bits"]) / total_bytes})
    reconstructed = sum(r["contribution"] for r in rows)
    if not np.isclose(reconstructed, total["delta_bpb"], rtol=1e-9, atol=1e-12):
        raise AssertionError("Las contribuciones por categoría no reconstruyen el ΔBPB total")
    return {"total": total, "categories": rows, "reconstructed_delta_bpb": reconstructed}


def t3_seed_summary(decompositions: dict[int, dict]) -> list[dict]:
    """Promediar por semilla emparejada las descomposiciones de `delta_bpb_by_category`.

    Recibe {semilla: descomposición} con las mismas categorías y bytes. Antes de
    resumir se comparan, contra la primera semilla, la lista completa y ordenada
    de categorías, los bytes totales y, por categoría, bytes y `byte_fingerprint`;
    cualquier categoría que falte o sobre en alguna semilla se rechaza en lugar
    de omitirse. Solo describe la media y el rango entre semillas; la
    incertidumbre por grupos de documentos se calcula con `bootstrap` en el
    análisis, no aquí. Una sola semilla queda marcada como descriptiva.
    """
    if not decompositions:
        raise ValueError("Sin semillas emparejadas")
    seeds = sorted(decompositions)
    reference = decompositions[seeds[0]]

    def signature(decomposition: dict) -> tuple:
        return (decomposition["total"]["bytes"],
                tuple((r["category"], r["bytes"], r.get("byte_fingerprint")) for r in decomposition["categories"]))

    expected = signature(reference)
    for seed in seeds[1:]:
        if signature(decompositions[seed]) != expected:
            raise ValueError(f"La semilla {seed} no comparte categorías, bytes o etiquetas con la semilla {seeds[0]}")
    first = reference["categories"]
    out = []
    for i, row in enumerate(first):
        rows = [decompositions[s]["categories"][i] for s in seeds]
        contributions = [r["contribution"] for r in rows]
        deltas = [r["delta_bpb"] for r in rows if r["delta_bpb"] is not None]
        out.append({"category": row["category"], "bytes": row["bytes"], "byte_share": row["byte_share"],
                    "seeds": seeds, "delta_bpb_mean": float(np.mean(deltas)) if deltas else None,
                    "contribution_mean": float(np.mean(contributions)),
                    "contribution_min": float(np.min(contributions)), "contribution_max": float(np.max(contributions)),
                    "status": "descriptive_single_seed" if len(seeds) == 1 else "paired_seeds"})
    return out
