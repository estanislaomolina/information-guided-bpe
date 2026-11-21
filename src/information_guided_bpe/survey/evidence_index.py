"""Índice de evidencia para la síntesis de resultados.

Cada afirmación tiene estado, fuente, condición y limitación. El módulo no
inventa resultados ni convierte implementación en ejecución/verificación.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


STATES = ("planned", "implemented", "executed", "verified")


def validate_evidence(entry: dict) -> None:
    required = ("id", "claim", "status", "source", "condition", "limitation")
    missing = [key for key in required if key not in entry]
    if missing:
        raise ValueError("Campos faltantes: " + ", ".join(missing))
    if entry["status"] not in STATES:
        raise ValueError("Estado de evidencia desconocido")
    if not all(isinstance(entry[key], str) and entry[key].strip()
               for key in required):
        raise ValueError("Los campos de evidencia deben ser texto no vacío")


def add_evidence(index: dict, entry: dict) -> dict:
    """Agregar una afirmación sin reemplazar ni degradar su estado."""
    validate_evidence(entry)
    entries = index.setdefault("entries", [])
    ranks = {state: rank for rank, state in enumerate(STATES)}
    for old in entries:
        if old["id"] == entry["id"]:
            if ranks[entry["status"]] < ranks[old["status"]]:
                raise ValueError("No se puede degradar el estado de una afirmación")
            old.update(entry)
            return old
    entries.append(dict(entry))
    return entry


def validate_index(index: dict) -> None:
    if not isinstance(index, dict) or not isinstance(index.get("entries"), list):
        raise ValueError("El índice debe contener una lista entries")
    ids = set()
    for entry in index["entries"]:
        validate_evidence(entry)
        if entry["id"] in ids:
            raise ValueError("ID de evidencia duplicado")
        ids.add(entry["id"])


def save_index(path: Path, index: dict) -> str:
    validate_index(index)
    text = json.dumps(index, ensure_ascii=False, indent=2,
                      sort_keys=True, allow_nan=False) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_index(path: Path) -> dict:
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_index(index)
    return index


def summarize(index: dict) -> dict[str, int]:
    validate_index(index)
    result = {state: 0 for state in STATES}
    for entry in index["entries"]:
        result[entry["status"]] += 1
    return result
