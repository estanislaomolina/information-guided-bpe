"""Adaptadores verificables para la hipótesis 4.

Los detectores reciben texto Unicode y devuelven rangos UTF-8
[inicio, fin). Esta API separa detección, normalización de offsets y
agregación; no convierte un detector aproximado en una etiqueta verificada.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
import unicodedata


Span = tuple[int, int]
SpanDetector = Callable[[str], Sequence[Span]]
LabeledSpanDetector = Callable[[str], Sequence[tuple[int, int, str]]]


def char_to_byte_offsets(text: str) -> list[int]:
    """Mapear posiciones de carácter a posiciones de byte UTF-8."""
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + len(char.encode("utf-8")))
    return offsets


def to_byte_spans(text: str, spans: Iterable[Sequence[object]],
                  *, offset_unit: str = "chars") -> list[Span]:
    """Convertir y validar spans de caracteres o bytes.

    `chars` cuenta posiciones Unicode; `bytes` usa offsets UTF-8 ya alineados.
    Los rangos deben ser válidos, medios abiertos y no cruzar caracteres.
    """
    byte_text = text.encode("utf-8")
    if offset_unit not in ("chars", "bytes"):
        raise ValueError("offset_unit debe ser 'chars' o 'bytes'")
    char_offsets = char_to_byte_offsets(text)
    result = []
    for span in spans:
        if len(span) != 2:
            raise ValueError("Cada span debe tener inicio y fin")
        start, end = span
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("Los offsets deben ser enteros")
        if offset_unit == "chars":
            if not 0 <= start <= end <= len(text):
                raise ValueError("Span de carácter fuera de rango")
            start = char_offsets[start]
            end = char_offsets[end]
        elif not 0 <= start <= end <= len(byte_text):
            raise ValueError("Span de byte fuera de rango")
        if start == end:
            raise ValueError("Los spans deben cubrir al menos un byte")
        result.append((start, end))
    result.sort()
    for previous, current in zip(result, result[1:]):
        if previous[1] > current[0]:
            raise ValueError("Los spans solapados no están definidos")
    if offset_unit == "bytes":
        for start, end in result:
            if not _valid_utf8_boundary(byte_text, start) or not _valid_utf8_boundary(byte_text, end):
                raise ValueError("Los offsets de byte cruzan un carácter UTF-8")
    return result


def _valid_utf8_boundary(text: bytes, offset: int) -> bool:
    if offset in (0, len(text)):
        return True
    byte = text[offset]
    return (byte & 0xC0) != 0x80


def ner_callable_adapter(extractor: Callable[[str], Iterable[Sequence[object]]],
                         *, offset_unit: str = "chars",
                         abstain_on_error: bool = False) -> SpanDetector:
    """Adaptar un extractor NER externo a la API común de H4."""
    def detector(text: str) -> list[Span]:
        try:
            spans = extractor(text)
            if spans is None:
                return []
            return to_byte_spans(text, spans, offset_unit=offset_unit)
        except Exception:
            if abstain_on_error:
                return []
            raise
    return detector


def language_callable_adapter(extractor: Callable[[str], Iterable[Sequence[object]]],
                              *, offset_unit: str = "chars",
                              abstain_on_error: bool = False) -> SpanDetector:
    """Adaptar un clasificador de idioma externo a rangos de bytes.

    El contrato no infiere idioma desde el nombre de fuente o script. El
    extractor debe excluir explícitamente segmentos desconocidos o devolver
    una abstención; esta función conserva solo los rangos que reporta.
    """
    return ner_callable_adapter(extractor, offset_unit=offset_unit,
                                abstain_on_error=abstain_on_error)


def script_detector(text: str,
                    scripts: Iterable[str] = ("Cyrl", "Arab", "Hebr", "Deva",
                                              "Thai", "Hani", "Hira", "Kana",
                                              "Hang", "Grek")) -> list[Span]:
    """Marcar spans donde Unicode usa uno de los scripts indicados."""
    names = set(scripts)
    offsets = char_to_byte_offsets(text)
    spans = []
    start = None
    for index, char in enumerate(text):
        # unicodedata no identifica scripts con precisión de CLDR. Esta
        # comprobación conservadora usa rangos Unicode ampliamente conocidos.
        matched = _script_name(char) in names
        if matched and start is None:
            start = index
        if not matched and start is not None:
            spans.append((offsets[start], offsets[index]))
            start = None
    if start is not None:
        spans.append((offsets[start], offsets[len(text)]))
    return spans


def _script_name(char: str) -> str:
    code = ord(char)
    if 0x0400 <= code <= 0x052F:
        return "Cyrl"
    if 0x0600 <= code <= 0x08FF:
        return "Arab"
    if 0x0590 <= code <= 0x05FF:
        return "Hebr"
    if 0x0900 <= code <= 0x097F:
        return "Deva"
    if 0x0E00 <= code <= 0x0E7F:
        return "Thai"
    if 0x4E00 <= code <= 0x9FFF:
        return "Hani"
    if 0x3040 <= code <= 0x309F:
        return "Hira"
    if 0x30A0 <= code <= 0x30FF:
        return "Kana"
    if 0xAC00 <= code <= 0xD7AF:
        return "Hang"
    if 0x0370 <= code <= 0x03FF:
        return "Grek"
    return "Latn"


def build_entity_frequency_index(texts: Iterable[str],
                                 extractor: SpanDetector,
                                 *, offset_unit: str = "bytes") -> Counter[str]:
    """Contar entidades normalizadas únicamente sobre textos de train."""
    index = Counter()
    for text in texts:
        spans = to_byte_spans(text, extractor(text), offset_unit=offset_unit)
        encoded = text.encode("utf-8")
        for start, end in spans:
            entity = encoded[start:end].decode("utf-8")
            index[" ".join(unicodedata.normalize("NFC", entity).casefold().split())] += 1
    return index


def rare_entity_detector(entity_index: Counter[str], max_count: int,
                         extractor: SpanDetector) -> SpanDetector:
    """Marcar entidades cuya frecuencia normalizada en train <= max_count."""
    if max_count < 0:
        raise ValueError("max_count no puede ser negativo")
    def detector(text: str) -> list[Span]:
        spans = to_byte_spans(text, extractor(text), offset_unit="bytes")
        encoded = text.encode("utf-8")
        result = []
        for start, end in spans:
            entity = encoded[start:end].decode("utf-8")
            normalized = " ".join(unicodedata.normalize("NFC", entity).casefold().split())
            if entity_index.get(normalized, 0) <= max_count:
                result.append((start, end))
        return result
    return detector


def span_metrics(predicted: Iterable[Span], gold: Iterable[Span]) -> dict:
    """Calcular precisión, recall y F1 exactos por span."""
    predicted_set, gold_set = set(predicted), set(gold)
    true_positive = len(predicted_set & gold_set)
    predicted_count = len(predicted_set)
    gold_count = len(gold_set)
    precision = true_positive / predicted_count if predicted_count else 0.0
    recall = true_positive / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicted": predicted_count,
        "gold": gold_count,
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def detector_quality(text: str, predicted: Iterable[Span],
                    gold: Iterable[Span]) -> dict:
    """Medir calidad sobre un texto anotado, distinguiendo abstenciones."""
    predicted_spans = to_byte_spans(text, predicted, offset_unit="bytes")
    gold_spans = to_byte_spans(text, gold, offset_unit="bytes")
    result = span_metrics(predicted_spans, gold_spans)
    result["abstained"] = not predicted_spans
    return result
