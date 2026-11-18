"""Lectura de documentos para los scripts del piloto.

Formatos: `jsonl` con la estructura de los datos preparados del repo
(`{"texts": {"en": ...}, "group": ...}`) o `text` (documentos separados por una
línea con solo `---`, o un archivo por documento si se pasa un directorio; el
grupo es el nombre de archivo, o el índice si hay un solo archivo).
"""

from __future__ import annotations

import json
from pathlib import Path


def read_documents(path: Path, language: str | None = None, max_documents: int | None = None):
    """Devolver (documentos, grupos)."""
    path = Path(path)
    documents, groups = [], []
    if path.is_dir():
        for file in sorted(path.glob("*.txt")):
            documents.append(file.read_text(encoding="utf-8"))
            groups.append(file.stem)
    elif path.suffix == ".jsonl":
        if language is None:
            raise ValueError("Con jsonl indicar --language")
        # JSON permite U+0085/U+2028 dentro de strings. str.splitlines() los
        # interpretaría como separadores y rompería documentos válidos (Dolma).
        # El iterador de archivo separa solo las líneas físicas del JSONL.
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                documents.append(row["texts"][language])
                groups.append(row["group"])
    else:
        for index, block in enumerate(path.read_text(encoding="utf-8").split("\n---\n")):
            if block.strip():
                documents.append(block)
                groups.append(index)
    if max_documents is not None:
        documents, groups = documents[:max_documents], groups[:max_documents]
    if not documents:
        raise ValueError(f"No se encontraron documentos en {path}")
    return documents, groups


def iter_documents(path: Path, language: str):
    """Recorrer un `jsonl` preparado documento por documento, sin cargarlo entero.

    Mismo orden, textos y separación de líneas que `read_documents`: el
    iterador de archivo corta solo en líneas físicas (U+2028 queda dentro del
    texto). Para el train del régimen grande (GiB), que no entra en una lista.
    """
    path = Path(path)
    if path.suffix != ".jsonl":
        raise ValueError("La lectura en streaming requiere un jsonl preparado")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)["texts"][language]


def read_documents_prefix(path: Path, language: str, limit: int):
    """(documentos, grupos, bytes) del mayor prefijo de un `jsonl` con a lo sumo `limit` bytes.

    Lee solo las líneas necesarias: sirve para tomar la muestra del tokenizador
    de un train de varios GiB sin cargarlo. Misma regla que
    `scale_run.prefix_size` sobre `read_documents`: documentos completos, falla
    si el archivo se agota antes del 95% del límite o si el primer documento
    ya lo supera.
    """
    path = Path(path)
    if path.suffix != ".jsonl":
        raise ValueError("La lectura en streaming requiere un jsonl preparado")
    if limit < 1:
        raise ValueError("Límite de bytes positivo")
    documents, groups, used, exhausted = [], [], 0, True
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["texts"][language]
            size = len(text.encode("utf-8"))
            if used + size > limit:
                exhausted = False
                break
            documents.append(text)
            groups.append(row["group"])
            used += size
    if exhausted and used < limit * 0.95:
        raise ValueError(f"El corpus tiene {used} bytes y la celda necesita {limit}: no alcanza")
    if not documents:
        raise ValueError("El primer documento supera el límite de bytes")
    return documents, groups, used
