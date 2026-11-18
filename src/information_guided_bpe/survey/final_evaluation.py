"""Puertas y recibos de la evaluación final.

El módulo impide mezclar desarrollo con test y exige que todas las
dependencias estén verificadas antes de registrar una apertura.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


VERSION = 1


def validate_gate(config: dict, dependencies: dict) -> dict:
    """Validar el checklist antes de permitir una apertura final."""
    if config.get("version") != VERSION:
        raise ValueError("Versión de evaluación final desconocida")
    required = ("protocol_15", "scale_17", "reservations_31",
                "h4_32", "blimp_33", "reversal_34", "tables_36")
    missing = [name for name in required if name not in dependencies]
    if missing:
        raise ValueError("Faltan dependencias: " + ", ".join(missing))
    unresolved = [name for name in required if dependencies[name] != "verified"]
    checks = {
        "test_not_open": bool(config.get("test_opened") is False),
        "authorization_present": bool(config.get("authorization")),
        "reserved_groups_accepted": bool(config.get("reserved_groups")),
        "no_historical_confirmation_reuse": bool(
            config.get("reuse_historical_confirmation") is False
        ),
        "dependencies_resolved": not unresolved,
    }
    allowed = all(checks.values())
    return {
        "allowed": allowed,
        "checks": checks,
        "unresolved_dependencies": unresolved,
    }


def prepare_opening(config: dict, dependencies: dict, *,
                    opened_by: str, opened_at: str) -> dict:
    """Crear el recibo de apertura una sola vez; no abre datos ni ejecuta test."""
    gate = validate_gate(config, dependencies)
    if not gate["allowed"]:
        raise PermissionError("La evaluación final no está habilitada")
    if not isinstance(opened_by, str) or not opened_by.strip():
        raise ValueError("opened_by es obligatorio")
    if not isinstance(opened_at, str) or not opened_at.strip():
        raise ValueError("opened_at es obligatorio")
    return {
        "version": VERSION,
        "status": "opened",
        "corpus": config["corpus"],
        "experiment": config["experiment"],
        "reserved_groups": sorted(config["reserved_groups"]),
        "protocol_sha256": sha256_json(config),
        "dependencies": dict(sorted(dependencies.items())),
        "opened_by": opened_by,
        "opened_at": opened_at,
    }


def sha256_json(value: dict) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def save_receipt(path: Path, receipt: dict) -> str:
    text = json.dumps(receipt, ensure_ascii=False, indent=2,
                      sort_keys=True, allow_nan=False) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
