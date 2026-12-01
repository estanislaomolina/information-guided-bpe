"""Detectores de entidades poco frecuentes e idioma para la hipótesis 4 completa (#32).

`categories.py` implementa `numbers` y `rare_types` y deja abierto el
reconocedor de entidades y el clasificador de idioma del survey, porque exigían
dependencias externas. Este módulo los incorpora **sin importar ninguna
biblioteca de PLN**: el reconocedor y el clasificador son funciones que se
inyectan, y los adaptadores a spaCy, lingua o fastText importan su biblioteca
solo cuando se los llama. Así `survey` sigue dependiendo solo de NumPy y se puede
comprobar todo el cableado con reconocedores de juguete.

Contratos (todos puros y deterministas con un modelo fijo):

- Reconocedor de entidades: `texto -> [(char_inicio, char_fin, etiqueta)]`, con
  posiciones en **caracteres** (como spaCy). Se convierten a bytes UTF-8 acá.
- Clasificador de idioma: `texto -> (código_de_idioma, confianza)`.
- Detector (igual que en `categories`): `texto -> [(byte_inicio, byte_fin)]`.

Qué sí y qué no resuelve:

- Una **entidad poco frecuente** es, según el survey, una entidad detectada con
  frecuencia en train menor a un umbral. Acá la frecuencia es la del texto de la
  entidad en una muestra de train (`count_entities`), y el umbral lo fija el
  protocolo antes de medir. `min_block_counts` ofrece un sustituto más barato
  (frecuencia mínima de sus bloques de pretokenización), declarado como proxy.
- Un **fragmento en otro idioma** se decide por segmento (línea u oración) y solo
  si el clasificador supera una confianza mínima. Segmentos cortos no se
  clasifican: su idioma es ambiguo y daría falsos positivos.
- Ninguno de los dos detectores está *validado* contra anotaciones reales:
  `score_detector` y `check_spans` dan las herramientas (precisión/recall por byte
  e invariantes de los rangos), pero la validación del modelo elegido sobre texto
  de desarrollo queda como paso pendiente, que requiere esos textos.
- `stopword_language` es una referencia mínima de cuatro idiomas para pruebas y
  como piso de comparación; no sustituye a un clasificador entrenado.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Callable, Iterable, Sequence

import numpy as np

from .categories import Detector, _char_to_byte
from .pretokenization import pretokenize

Recognizer = Callable[[str], Sequence[tuple[int, int, str]]]
LanguageClassifier = Callable[[str], tuple[str, float]]


# --------------------------------------------------------------------------- invariantes
def check_spans(text: str, spans: Sequence[tuple[int, int]]) -> None:
    """Exige rangos de bytes ordenados, dentro del texto y sobre fronteras UTF-8.

    Un rango que corta un carácter por la mitad rompería la agregación por
    categoría (los bytes de un token no podrían repartirse sin pérdida).
    """
    data = text.encode("utf-8")
    boundary = np.array([(b & 0xC0) != 0x80 for b in data] + [True])
    previous = 0
    for start, end in spans:
        if not (0 <= start < end <= len(data)):
            raise ValueError(f"Rango fuera del texto o vacío: {(start, end)}")
        if start < previous:
            raise ValueError("Los rangos deben estar ordenados y no superponerse")
        if not (boundary[start] and boundary[end]):
            raise ValueError(f"El rango {(start, end)} corta un carácter UTF-8")
        previous = end


def _merge(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Ordena y une rangos superpuestos o contiguos."""
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def _to_bytes(text: str, char_spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    offsets = _char_to_byte(text)
    out = []
    for start, end in char_spans:
        if not (0 <= start <= end <= len(text)):
            raise ValueError(f"Rango de caracteres fuera del texto: {(start, end)}")
        out.append((offsets[start], offsets[end]))
    return out


# --------------------------------------------------------------------------- entidades
def entities(recognizer: Recognizer, labels: Iterable[str] | None = None) -> Detector:
    """Todas las entidades del reconocedor (opcionalmente solo ciertas etiquetas)."""
    wanted = None if labels is None else set(labels)

    def detector(text: str) -> list[tuple[int, int]]:
        found = [(s, e) for s, e, label in recognizer(text) if wanted is None or label in wanted]
        return _merge(_to_bytes(text, found))
    return detector


def count_entities(recognizer: Recognizer, texts: Iterable[str], labels: Iterable[str] | None = None) -> Counter:
    """Frecuencia de cada texto de entidad en una muestra de train.

    Se cuenta la cadena exacta (sin normalizar mayúsculas), de modo que «Paris» y
    «paris» son entidades distintas; es una decisión simple y declarada. Usar solo
    texto de train: contar en desarrollo filtraría información de evaluación.
    """
    wanted = None if labels is None else set(labels)
    counts: Counter = Counter()
    for text in texts:
        for s, e, label in recognizer(text):
            if wanted is None or label in wanted:
                counts[text[s:e]] += 1
    return counts


def rare_entities(recognizer: Recognizer, train_entity_counts: Counter, max_count: int,
                  labels: Iterable[str] | None = None) -> Detector:
    """Entidades cuya frecuencia en train es <= `max_count` (las no vistas cuentan 0)."""
    if max_count < 0:
        raise ValueError("max_count no puede ser negativo")
    wanted = None if labels is None else set(labels)

    def detector(text: str) -> list[tuple[int, int]]:
        found = [(s, e) for s, e, label in recognizer(text)
                 if (wanted is None or label in wanted) and train_entity_counts.get(text[s:e], 0) <= max_count]
        return _merge(_to_bytes(text, found))
    return detector


def min_block_counts(recognizer: Recognizer, train_block_counts: Counter, max_count: int,
                     scheme: str = "whitespace", labels: Iterable[str] | None = None) -> Detector:
    """Proxy barato: entidad cuyo bloque de pretokenización menos frecuente es raro.

    Evita contar entidades en todo train (no hace falta correr el reconocedor sobre
    GiB de texto), a costa de no medir la frecuencia de la entidad completa: «New
    York» tendría la frecuencia de su bloque más raro. Reportarlo como proxy.
    Usa el mismo esquema y los mismos conteos que `categories.rare_types`.
    """
    wanted = None if labels is None else set(labels)

    def detector(text: str) -> list[tuple[int, int]]:
        spans = []
        for s, e, label in recognizer(text):
            if wanted is not None and label not in wanted:
                continue
            blocks = [b for b in pretokenize(text[s:e], scheme) if b.strip()]
            if blocks and min(train_block_counts.get(b, 0) for b in blocks) <= max_count:
                spans.append((s, e))
        return _merge(_to_bytes(text, spans))
    return detector


def spacy_recognizer(nlp) -> Recognizer:
    """Adaptador para un `spacy.Language` ya cargado (se inyecta; acá no se importa spaCy).

    Fijar y registrar el nombre y la versión del modelo: otra versión puede
    etiquetar distinto y cambiaría las categorías entre corridas.
    """
    def recognizer(text: str):
        return [(e.start_char, e.end_char, e.label_) for e in nlp(text).ents]
    return recognizer


# --------------------------------------------------------------------------- idioma
_SEGMENT = re.compile(r"[^\n.!?]+[.!?]*")


def segments(text: str, min_chars: int = 20) -> list[tuple[int, int]]:
    """Segmentos candidatos (oraciones o líneas) como rangos de caracteres.

    Se descartan los de menos de `min_chars` letras no blancas: no alcanzan para
    decidir un idioma.
    """
    out = []
    for match in _SEGMENT.finditer(text):
        piece = match.group()
        if len(re.sub(r"\W", "", piece)) >= min_chars:
            out.append((match.start(), match.end()))
    return out


def foreign_language(classifier: LanguageClassifier, base_language: str = "en", min_confidence: float = 0.8,
                     min_chars: int = 20) -> Detector:
    """Segmentos clasificados con confianza como distintos de `base_language`.

    No marca segmentos cortos ni dudosos. La decisión es por segmento, no por
    palabra: una cita breve en otro idioma dentro de una oración en inglés no se
    detecta. Las posiciones se devuelven recortando los blancos de los bordes.
    """
    if not 0 < min_confidence <= 1:
        raise ValueError("min_confidence debe estar en (0, 1]")

    def detector(text: str) -> list[tuple[int, int]]:
        spans = []
        for start, end in segments(text, min_chars):
            language, confidence = classifier(text[start:end])
            if language != base_language and confidence >= min_confidence:
                piece = text[start:end]
                lead = len(piece) - len(piece.lstrip())
                trail = len(piece) - len(piece.rstrip())
                spans.append((start + lead, end - trail))
        return _merge(_to_bytes(text, spans))
    return detector


_STOPWORDS = {
    "en": "the of and to in is that it for with as was on are this be by at from or an have not they".split(),
    "es": "el la de que y en los del se las por un para con no una su al lo como más pero sus le ya o".split(),
    "fr": "le la les de des et en un une est que pour dans qui au du pas sur ce il elle plus par".split(),
    "de": "der die das und ist nicht ein eine zu den mit von sich auf für auch dem im es sie ich".split(),
}


def stopword_language(text: str) -> tuple[str, float]:
    """Referencia mínima por palabras funcionales (en, es, fr, de). No es un modelo.

    Confianza = parte de las palabras funcionales halladas que pertenece al
    idioma ganador; con menos de tres aciertos devuelve `("und", 0.0)`. Sirve para
    probar el cableado y como piso de comparación de un clasificador real, que
    es el que debe usarse en la medición (lingua, fastText u otro fijado antes).
    """
    words = re.findall(r"\w+", text.lower())
    hits = {lang: sum(w in set(sw) for w in words) for lang, sw in _STOPWORDS.items()}
    total = sum(hits.values())
    best = max(hits, key=lambda k: (hits[k], k))
    if hits[best] < 3 or total == 0:
        return "und", 0.0
    return best, hits[best] / total


def lingua_classifier(detector) -> LanguageClassifier:
    """Adaptador para un `lingua.LanguageDetector` (se inyecta; acá no se importa lingua)."""
    def classify(text: str) -> tuple[str, float]:
        values = detector.compute_language_confidence_values(text)
        if not values:
            return "und", 0.0
        top = values[0]
        return top.language.iso_code_639_1.name.lower(), float(top.value)
    return classify


def fasttext_classifier(model) -> LanguageClassifier:
    """Adaptador para un modelo fastText `lid.*` ya cargado (se inyecta)."""
    def classify(text: str) -> tuple[str, float]:
        labels, probs = model.predict(text.replace("\n", " "), k=1)
        return labels[0].removeprefix("__label__"), float(probs[0])
    return classify


# --------------------------------------------------------------------------- validación
def score_detector(detector: Detector, examples: Sequence[tuple[str, Sequence[tuple[int, int]]]]) -> dict:
    """Precisión, recall y F1 **por byte** contra anotaciones de referencia.

    `examples` son pares `(texto, rangos_de_bytes_correctos)`. Se mide por byte (no
    por entidad) porque es la unidad con que `categories.aggregate_by_category`
    reparte la pérdida. También informa cuántos bytes anotados y predichos hubo;
    sin soporte suficiente las tres medidas no son interpretables.
    """
    tp = fp = fn = 0
    for text, gold in examples:
        predicted = _merge(detector(text))
        check_spans(text, predicted)
        check_spans(text, gold)
        n = len(text.encode("utf-8"))
        p, g = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        for s, e in predicted:
            p[s:e] = True
        for s, e in gold:
            g[s:e] = True
        tp += int((p & g).sum())
        fp += int((p & ~g).sum())
        fn += int((~p & g).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"tp_bytes": tp, "fp_bytes": fp, "fn_bytes": fn, "precision": precision, "recall": recall, "f1": f1,
            "gold_bytes": tp + fn, "predicted_bytes": tp + fp, "documents": len(examples)}


def validate_detector(detector: Detector, examples, *, min_precision: float, min_recall: float,
                      min_gold_bytes: int = 1000) -> dict:
    """`score_detector` más la decisión frente a umbrales fijados antes de medir.

    Los umbrales no se eligen mirando el resultado: los fija el protocolo (#15).
    Con menos de `min_gold_bytes` anotados no se decide (`passed=None`).
    """
    score = score_detector(detector, examples)
    if score["gold_bytes"] < min_gold_bytes or score["precision"] is None or score["recall"] is None:
        passed = None
    else:
        passed = bool(score["precision"] >= min_precision and score["recall"] >= min_recall)
    return {**score, "min_precision": min_precision, "min_recall": min_recall,
            "min_gold_bytes": min_gold_bytes, "passed": passed}
