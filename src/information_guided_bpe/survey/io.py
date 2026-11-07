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
        for line in path.read_text(encoding="utf-8").splitlines():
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
