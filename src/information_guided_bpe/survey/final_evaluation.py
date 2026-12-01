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
    unresolved = [name for name in required
                  if dependencies[name] != "verified" and not _h4_scope_restricted(name, dependencies[name], config)]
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


H4_RESTRICTED = "confirmatory_scope_numbers_only"
CONFIG_PATH = Path("configs/final_evaluation_v1.json")


def _h4_scope_restricted(name: str, status: str, config: dict) -> bool:
    """Aceptar H4 sin detectores validados solo si el alcance confirmatorio se limitó a números.

    La decisión de #32 deja entidades e idioma como exploratorios. El gate no la
    trata como validación de los detectores: exige que la configuración declare
    `detectors_validated: false` y que la única categoría confirmatoria sea `numbers`.
    """
    h4 = config.get("h4", {})
    return (name == "h4_32" and status == H4_RESTRICTED
            and h4.get("confirmatory_categories") == ["numbers"]
            and h4.get("detectors_validated") is False)


def load_config(root: Path) -> tuple[dict, dict]:
    """Leer la configuración de apertura y verificar sus referencias antes del gate.

    Los 30.939 grupos no se copian en Git: se cargan desde `groups.json` y se
    comprueban contra el SHA del manifiesto y de la configuración. También se
    verifican los SHA de la decisión de H4 y de los protocolos congelados.
    """
    root = Path(root)
    config = json.loads((root / CONFIG_PATH).read_text(encoding="utf-8"))
    manifest = json.loads((root / MANIFEST_PATH).read_text(encoding="utf-8"))
    reference = config["reserved_groups_reference"]
    raw = (root / reference["path"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != reference["sha256"] or digest != manifest["groups_sha256"]:
        raise ValueError("groups.json no coincide con la configuración y el manifiesto")
    groups = json.loads(raw)["groups"]
    if len(groups) != reference["groups"] or len(set(groups)) != len(groups):
        raise ValueError("Cantidad de grupos reservados incompatible")
    checks = {config["h4"]["decision"]: config["h4"]["decision_sha256"], **config["frozen_inputs_sha256"]}
    for path, expected in checks.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} cambió después de fijar el alcance")
    decision = json.loads((root / config["h4"]["decision"]).read_text(encoding="utf-8"))
    if (decision["status"] != H4_RESTRICTED or decision["detectors_validated"] is not False
            or decision["confirmatory_categories"] != config["h4"]["confirmatory_categories"]):
        raise ValueError("La decisión de H4 no coincide con la configuración de apertura")
    return {**config, "reserved_groups": groups}, dict(config["dependencies"])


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


def verified_checkpoints(artifact_root: Path, config: dict, evidence: dict) -> list[dict]:
    """Preparar las entradas de inferencia a partir del registro auditado de desarrollo."""
    from . import scale, scale_run

    artifact_root = Path(artifact_root)
    if (evidence["status"] != "development_audited"
            or evidence["audit_provenance"]["split"] != "model_dev"
            or evidence["matrix"]["complete"] is not True):
        raise ValueError("Se requiere una matriz de desarrollo completa y auditada")
    cells = {scale_run.cell_id(cell): cell for cell in scale.expand_grids(config)}
    runs = {run["cell"]: run for run in evidence["runs"]}
    if runs.keys() != cells.keys() or len(runs) != len(evidence["runs"]):
        raise ValueError("La evidencia no cubre exactamente la matriz configurada")

    tokenizers = {}
    plan = []
    for cell_id, cell in cells.items():
        audited = runs[cell_id]
        folder = artifact_root / config["output_root"] / cell_id
        raw = (folder / "result.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != audited["result_sha256"]:
            raise ValueError(f"{cell_id}: resultado distinto del auditado")
        result = json.loads(raw)
        if result["cell"] != cell:
            raise ValueError(f"{cell_id}: configuración de corrida incompatible")
        tokenizer = artifact_root / config["tokenizer_dir"] / f"{cell['rule']}_{cell['vocab_size']}.json"
        if tokenizer not in tokenizers:
            tokenizers[tokenizer] = scale_run.file_sha256(tokenizer)
        if tokenizers[tokenizer] != result["provenance"]["inputs"]["tokenizer"]:
            raise ValueError(f"{cell_id}: tokenizador distinto del auditado")
        final = folder / "model.pt"
        comparison = result["train"]["compute_comparison"]
        if (result["train"]["checkpoint_sha256"] != audited["checkpoint_sha256"]
                or comparison["status"] != audited["compute_status"]
                or scale_run.file_sha256(final) != audited["checkpoint_sha256"]):
            raise ValueError(f"{cell_id}: checkpoint final o estado de cómputo incompatible")
        plan.append({"cell": cell_id, "policy": "equal_exposure", "model": final, "tokenizer": tokenizer})
        if comparison["status"] == "not_reached":
            continue
        if comparison["status"] != "reached":
            raise ValueError(f"{cell_id}: estado de cómputo desconocido")
        cut_folder = folder / scale_run.COMPUTE_FOLDER
        raw = (cut_folder / "comparison.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != audited["compute_receipt_sha256"]:
            raise ValueError(f"{cell_id}: recibo de igual cómputo distinto del auditado")
        cut = cut_folder / "model.pt"
        if scale_run.file_sha256(cut) != json.loads(raw)["files"]["model.pt"]:
            raise ValueError(f"{cell_id}: checkpoint de igual cómputo incompatible")
        plan.append({"cell": cell_id, "policy": "bpe_checkpoint_v1", "model": cut, "tokenizer": tokenizer})
    return plan
