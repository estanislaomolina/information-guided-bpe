"""Puertas y recibos de la evaluación final.

El módulo impide mezclar desarrollo con test y exige que todas las
dependencias estén verificadas antes de registrar una apertura.
"""

from __future__ import annotations

import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

from . import ledger


VERSION = 1
OPENING_PATH = Path("outputs/final_evaluation_v1/opening.json")
MANIFEST_PATH = Path("docs/datos/dolma_final_accepted_v1_manifest.json")
TEST_PATH = Path("data/dolma_final_accepted_v1/final_test.jsonl")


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


def record_opening(root: Path, config: dict, dependencies: dict, *,
                   opened_by: str, opened_at: str) -> Path:
    """Persistir el consumo de la cohorte aceptada antes de devolver el recibo.

    Verifica la metadata de grupos y combina ambos registros. El llamador debe
    usar el recibo resultante y validar el SHA del archivo de test antes de medir.
    La publicación exclusiva impide una segunda apertura en el mismo registro.
    """
    root = Path(root)
    receipt = prepare_opening(config, dependencies, opened_by=opened_by, opened_at=opened_at)
    output = root / OPENING_PATH
    if output.exists():
        raise FileExistsError("Ya hay una apertura registrada")

    manifest_raw = (root / MANIFEST_PATH).read_bytes()
    manifest = json.loads(manifest_raw)
    if (manifest["status"] != "accepted_for_future_predictive_evaluation"
            or manifest["predictive_test_opened"] is not False):
        raise ValueError("La cohorte del manifiesto no está disponible para la primera apertura")
    if manifest["file"] != TEST_PATH.name or (root / TEST_PATH).stat().st_size != manifest["file_bytes"]:
        raise ValueError("El archivo de la cohorte no coincide con el manifiesto")

    historical = ledger.load(root / "configs/partition_ledger.json")
    reserve = ledger.load(root / "configs/main_reserve_ledger_v1.json")
    audits = [entry for entry in reserve["entries"]
              if entry["corpus"] == config["corpus"]
              and entry["experiment"] == "dolma_final_accepted_v1"
              and entry["purpose"] == "integrity_audit"]
    if len(audits) != 1:
        raise ValueError("Falta el registro único de integridad de la cohorte")
    accepted = audits[0]
    groups = accepted["groups"]
    reference = accepted["groups_reference"]
    if (ledger.predictively_exposed(accepted)
            or accepted["sha256"] != manifest["file_sha256"]
            or reference["sha256"] != manifest["groups_sha256"]
            or len(set(groups)) != len(groups)
            or len(groups) != manifest["groups"]
            or sorted(groups) != receipt["reserved_groups"]):
        raise ValueError("Los grupos aceptados no coinciden con el manifiesto y la apertura")

    combined = {"version": ledger.VERSION, "entries": historical["entries"] + reserve["entries"]}
    opening = ledger.consume(combined, corpus=receipt["corpus"],
                             experiment=receipt["experiment"], groups=groups,
                             original_groups=accepted["original_groups"],
                             evidence=str(output.relative_to(root).as_posix()))
    opening["sha256"] = manifest["file_sha256"]
    opening["bytes"] = accepted["bytes"]
    # Una vez hidratadas, las referencias relativas se guardan como listas.
    for entry in combined["entries"]:
        entry.pop("groups_reference", None)
    receipt["manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
    receipt["groups_sha256"] = manifest["groups_sha256"]
    receipt["test_sha256"] = manifest["file_sha256"]

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            payload = json.dumps({"receipt": receipt, "ledger": combined}, ensure_ascii=False,
                                 allow_nan=False, indent=2) + "\n"
            handle.write(payload.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.link(temporary, output)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
    return output


def load_opened_documents(root: Path) -> tuple[list[str], list[str]]:
    """Entregar al evaluador solo la cohorte íntegra que ya figura como consumida."""
    root = Path(root)
    bundle = json.loads((root / OPENING_PATH).read_bytes())
    receipt = bundle["receipt"]
    manifest_raw = (root / MANIFEST_PATH).read_bytes()
    manifest = json.loads(manifest_raw)
    if (receipt["status"] != "opened"
            or hashlib.sha256(manifest_raw).hexdigest() != receipt["manifest_sha256"]
            or manifest["file_sha256"] != receipt["test_sha256"]):
        raise ValueError("El recibo de apertura no corresponde al manifiesto")
    consumed = [entry for entry in bundle["ledger"]["entries"]
                if entry["corpus"] == receipt["corpus"]
                and entry["experiment"] == receipt["experiment"]
                and entry["split"] == "final_test"
                and entry["purpose"] == "confirmation"
                and entry["status"] == "opened"]
    if (len(consumed) != 1 or consumed[0]["sha256"] != receipt["test_sha256"]
            or consumed[0]["groups"] != receipt["reserved_groups"]):
        raise ValueError("Falta un consumo compatible con la apertura")

    digest = hashlib.sha256()
    documents, groups = [], []
    with (root / TEST_PATH).open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                row = json.loads(line)
                documents.append(row["texts"]["en"])
                groups.append(row["group"])
    if (digest.hexdigest() != receipt["test_sha256"]
            or len(documents) != manifest["documents"]
            or set(groups) != set(receipt["reserved_groups"])):
        raise ValueError("El test no coincide con la cohorte consumida")
    return documents, groups
