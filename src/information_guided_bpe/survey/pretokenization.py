"""Esquemas de pretokenización y diagnósticos para decidir entre ellos.

Contexto. La referencia (`bpe.pretokenize`) separa bloques de espacios de
bloques de no-espacios (`\\s+|\\S+`). Consecuencias medibles con este módulo:

- Cada espacio entre palabras es un pretoken propio, que nunca se fusiona con
  la palabra: al menos dos tokens por palabra, así que bytes/token tiene un
  techo cercano a (largo medio de palabra + 1) / 2, sin importar el vocabulario.
- Alrededor de la mitad de los tokens son bloques de espacios, y el CV de la
  información queda en parte determinado por ellos y no por las fusiones.
- Si el texto trae la puntuación separada por espacios (como el XML de OPUS,
  que une los elementos `<w>` con un espacio), cada signo es un pretoken más.

`gpt2` es la alternativa estándar: el espacio inicial va pegado a la palabra
(" the"), la puntuación se agrupa aparte y los dígitos forman sus propios
bloques. Se implementa con `re` de la biblioteca estándar (sin `\\p{L}`), de
modo que "letra" es `[^\\W\\d_]`; en texto NFC coincide con el esquema original
de GPT-2. Texto con acentos descompuestos (NFD) separaría la marca combinante.

Decisión operativa. El esquema por defecto sigue siendo `whitespace`: todos los
resultados de los notebooks 05-12 dependen de él. Cambiarlo es una decisión del
experimento principal y requiere reentrenar; este módulo solo permite medir la
diferencia y usar el otro esquema de punta a punta.

Solo biblioteca estándar.
"""

from __future__ import annotations

import re
from typing import Iterable

from ..bpe import pretokenize as _whitespace_pretokenize

SCHEMES = ("whitespace", "gpt2")

# Contracciones inglesas, palabra/dígitos/otros con un espacio opcional delante
# y bloques de espacios. `\s+(?!\S)` deja el último espacio para la palabra que
# sigue, como en GPT-2.
_GPT2 = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

_ASCII_SPACE = b" \t\n\r\x0b\x0c"


def check_scheme(scheme: str) -> str:
    if scheme not in SCHEMES:
        raise ValueError(f"Esquema de pretokenización desconocido: {scheme!r}; usar uno de {SCHEMES}")
    return scheme


def pretokenize(text: str, scheme: str = "whitespace") -> list[bytes]:
    """Partir el texto en bloques que cubren todos sus bytes UTF-8, sin cruces.

    `whitespace` delega en la referencia, por lo que es idéntico a
    `information_guided_bpe.pretokenize`.
    """
    check_scheme(scheme)
    if scheme == "whitespace":
        return _whitespace_pretokenize(text)
    return [part.encode("utf-8") for part in _GPT2.findall(text)]


def is_whitespace_piece(piece: bytes) -> bool:
    """Pieza formada solo por espacios ASCII (los bloques que no se fusionan en `whitespace`)."""
    return not piece.strip(_ASCII_SPACE)


def check_partition(texts: Iterable[str], scheme: str) -> None:
    """Verificar que los bloques reconstruyen exactamente cada texto."""
    for text in texts:
        if b"".join(pretokenize(text, scheme)) != text.encode("utf-8"):
            raise AssertionError(f"El esquema {scheme} no conservó todos los bytes")


_PUNCTUATION = ",.;:!?"


def spacing_report(texts: Iterable[str]) -> dict:
    """Medir si la puntuación viene separada por un espacio ("dijo , y .").

    Texto natural da cerca de 0; texto reconstruido uniendo tokens con espacios
    (OPUS) da cerca de 1. Es un diagnóstico de los datos, no una corrección.
    """
    marks = spaced = 0
    quotes = spaced_quotes = 0
    for text in texts:
        for index, char in enumerate(text):
            if char in _PUNCTUATION:
                marks += 1
                spaced += index > 0 and text[index - 1] == " "
            elif char in "\"“”«»":
                quotes += 1
                spaced_quotes += index > 0 and text[index - 1] == " " or index + 1 < len(text) and text[index + 1] == " "
    return {"punctuation_marks": marks, "share_preceded_by_space": spaced / marks if marks else None,
            "quotes": quotes, "share_quotes_next_to_space": spaced_quotes / quotes if quotes else None}


def tokenization_report(tokenizer, texts: Iterable[str], scheme: str | None = None) -> dict:
    """Estadísticos de segmentación sin entrenar modelos.

    `share_whitespace_tokens` es la fracción de tokens formados solo por
    espacios; con `whitespace` está cerca de la mitad y no puede bajar con el
    vocabulario. `bytes_per_token` incluye esos tokens.
    """
    scheme = check_scheme(scheme or getattr(tokenizer, "pretokenization", "whitespace"))
    cache: dict[bytes, tuple[int, ...]] = {}
    tokens = whitespace_tokens = total_bytes = parts_count = whitespace_parts = 0
    vocabulary = tokenizer.vocabulary
    for text in texts:
        for part in pretokenize(text, scheme):
            if part not in cache:
                cache[part] = tokenizer.encode_part(part)
            ids = cache[part]
            parts_count += 1
            whitespace_parts += is_whitespace_piece(part)
            tokens += len(ids)
            total_bytes += len(part)
            whitespace_tokens += sum(is_whitespace_piece(vocabulary[i]) for i in ids)
    if not tokens:
        raise ValueError("Se requiere texto para medir la segmentación")
    return {"pretokenization": scheme, "tokens": tokens, "bytes": total_bytes,
            "bytes_per_token": total_bytes / tokens, "tokens_per_byte": tokens / total_bytes,
            "share_whitespace_tokens": whitespace_tokens / tokens,
            "share_whitespace_parts": whitespace_parts / parts_count,
            "tokens_per_part": tokens / parts_count,
            "vocabulary_whitespace_pieces": sum(is_whitespace_piece(p) for p in vocabulary[256:])}
