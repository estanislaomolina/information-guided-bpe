"""Auditoría de copias y grupos entre particiones de un corpus.

La auditoría compara identificadores y texto normalizado entre una referencia
ya expuesta y una reserva candidata. No abre fuentes remotas ni decide por sí
sola que una reserva sea independiente: sus falsos negativos, límites de
muestreo y grupos faltantes deben quedar en el informe.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata


VERSION = 1
_WORD = re.compile(r"\w+", re.UNICODE)


def validate_config(config: dict) -> None:
    """Validar los parámetros que afectan a la comparación."""
    if config.get("version") != VERSION:
        raise ValueError(f"Versión de auditoría desconocida: {config.get('version')}")
    if not 1 <= config.get("shingle_words", 0):
        raise ValueError("shingle_words debe ser positivo")
    if not 0 <= config.get("near_jaccard", -1) <= 1:
        raise ValueError("near_jaccard debe estar entre 0 y 1")
    if not 1 <= config.get("max_candidates_per_record", 0):
        raise ValueError("max_candidates_per_record debe ser positivo")


def normalize_text(text: str) -> str:
    """Normalizar solo para detectar copias; no modifica el corpus evaluado."""
    if not isinstance(text, str):
        raise TypeError("El texto debe ser una cadena")
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _shingles(text: str, width: int) -> frozenset[str]:
    words = _WORD.findall(normalize_text(text))
    if len(words) < width:
        return frozenset()
    return frozenset(" ".join(words[i:i + width]) for i in range(len(words) - width + 1))


def _record(record: dict, *, source: str, split: str, group_field: str,
            shingle_words: int = 5) -> dict:
    if not isinstance(record.get("id"), (str, int)):
        raise ValueError("Cada registro debe tener un id string o entero")
    if group_field not in record or not record[group_field]:
        raise ValueError(f"Cada registro debe tener {group_field!r}")
    text = record.get("text")
    normalized = normalize_text(text)
    original_groups = record.get("original_groups")
    if original_groups is None:
        original_groups = [record.get("original_group", record[group_field])]
    if not original_groups or any(not group for group in original_groups):
        raise ValueError("original_groups no puede estar vacío")
    return {
        "id": str(record["id"]),
        "source": source,
        "split": split,
        "group": str(record[group_field]),
        "original_groups": sorted({str(group) for group in original_groups}),
        "bytes": len(text.encode("utf-8")),
        "normalized_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "_normalized": normalized,
        "_shingles": _shingles(normalized, shingle_words),
    }


def load_jsonl(path: Path, *, source: str, split: str, group_field: str = "group",
               shingle_words: int = 5) -> list[dict]:
    """Leer una partición local sin conservar el texto completo en el informe."""
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                records.append(_record(row, source=source, split=split, group_field=group_field,
                                       shingle_words=shingle_words))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Registro inválido en {path}:{line_number}: {exc}") from exc
    return records


def sha256_file(path: Path) -> str:
    """Calcular el hash de una entrada local por bloques."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_dolma_manifest(path: Path) -> dict:
    """Extraer los campos necesarios del manifiesto compartido de Dolma."""
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "dolma_disk_manifest_v1":
        raise ValueError("Formato de manifiesto Dolma inesperado")
    test_status = manifest.get("test_status")
    if test_status is not None and not isinstance(test_status, str):
        raise ValueError("test_status debe ser una cadena")
    splits = manifest.get("splits")
    reserved = manifest.get("reserved_sources")
    if not isinstance(splits, dict) or not isinstance(reserved, list):
        raise ValueError("El manifiesto no incluye particiones o reservas")
    required_splits = ("train", "model_dev", "signal_dev")
    missing = [name for name in required_splits if name not in splits]
    if missing:
        raise ValueError("Faltan particiones en el manifiesto: " + ", ".join(missing))
    return {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "format": manifest["format"],
        "corpus": manifest.get("corpus", "Dolma"),
        "reserved_sources": sorted(map(str, reserved)),
        "splits": {name: splits[name] for name in required_splits},
        "test_status": manifest.get("test_status", "reservation_pending"),
        "workspace_bytes": manifest.get("workspace_bytes"),
        "identity": manifest.get("identity"),
    }


def verify_local_snapshot(snapshot_dir: Path, published_manifest: Path) -> dict:
    """Verificar el snapshot revalidado sin abrir fuentes reservadas."""
    folder = Path(snapshot_dir)
    expected_manifest = Path(published_manifest)
    extracted_manifest = folder / "manifest.json"
    if not extracted_manifest.is_file():
        raise FileNotFoundError("Falta data/dolma_scale_main_v1/manifest.json")
    if sha256_file(extracted_manifest) != sha256_file(expected_manifest):
        raise ValueError("El manifiesto extraído no coincide con el publicado")

    raw = json.loads(extracted_manifest.read_text(encoding="utf-8"))
    files = {}
    for split_name, split in raw["splits"].items():
        jsonl = folder / split["path"]
        if not jsonl.is_file():
            raise FileNotFoundError(f"Falta el split {jsonl}")
        if sha256_file(jsonl) != split["sha256"]:
            raise ValueError(f"SHA-256 incompatible en {split['path']}")
        files[split_name] = {
            "path": str(jsonl),
            "physical_jsonl_bytes": jsonl.stat().st_size,
            "logical_manifest_bytes": split["bytes"].get("en"),
            "sha256": split["sha256"],
        }

        groups_path = folder / split["groups_file"]
        if not groups_path.is_file():
            raise FileNotFoundError(f"Falta el archivo de grupos {groups_path}")
        if sha256_file(groups_path) != split["groups_sha256"]:
            raise ValueError(f"SHA-256 incompatible en {split['groups_file']}")

    return {
        "status": "snapshot_verified",
        "manifest_sha256": sha256_file(extracted_manifest),
        "splits": files,
        "reserved_sources": sorted(map(str, raw["reserved_sources"])),
        "test_status": raw["test_status"],
        "reservation_opened": False,
        "limitations": [
            "La verificación no abre fuentes reservadas.",
            "La independencia real requiere el cruce autorizado con esas fuentes.",
        ],
    }


def audit_records(reference: list[dict], reserved: list[dict], config: dict) -> dict:
    """Comparar dos conjuntos de registros y devolver un informe auditable.

    La búsqueda aproximada usa un índice invertido de shingles para evitar una
    comparación cartesiana. Si el límite de candidatos se alcanza, el informe
    lo declara como limitación y nunca presenta la reserva como certificada.
    """
    validate_config(config)
    reference = [_record(r, source="reference", split="exposed", group_field="group",
                         shingle_words=config["shingle_words"])
                 if "_shingles" not in r else {**r, "_shingles": _shingles(r["_normalized"], config["shingle_words"])}
                 for r in reference]
    reserved = [_record(r, source="reserved", split="candidate", group_field="group",
                        shingle_words=config["shingle_words"])
                if "_shingles" not in r else {**r, "_shingles": _shingles(r["_normalized"], config["shingle_words"])}
                for r in reserved]

    exact = defaultdict(list)
    shingle_index = defaultdict(set)
    for index, row in enumerate(reference):
        exact[row["normalized_sha256"]].append(index)
        for shingle in row["_shingles"]:
            shingle_index[shingle].add(index)

    matches = []
    candidate_limit_hits = 0
    for candidate in reserved:
        exact_hits = exact.get(candidate["normalized_sha256"], [])
        for index in exact_hits:
            matches.append(_match(candidate, reference[index], "exact", 1.0))
        candidate_ids = set()
        for shingle in candidate["_shingles"]:
            candidate_ids.update(shingle_index[shingle])
        if len(candidate_ids) > config["max_candidates_per_record"]:
            candidate_limit_hits += 1
            candidate_ids = set(sorted(candidate_ids)[:config["max_candidates_per_record"]])
        for index in sorted(candidate_ids):
            other = reference[index]
            if other["normalized_sha256"] == candidate["normalized_sha256"]:
                continue
            score = _jaccard(candidate["_shingles"], other["_shingles"])
            if score >= config["near_jaccard"]:
                matches.append(_match(candidate, other, "near", score))

    reference_groups = _groups(reference)
    reserved_groups = _groups(reserved)
    group_conflicts = sorted(reference_groups & reserved_groups)
    matched_groups = sorted({m["reserved_group"] for m in matches})
    status = "review_required" if matches or group_conflicts or candidate_limit_hits else "no_conflict_observed"
    return {
        "version": VERSION,
        "status": status,
        "reference_records": len(reference),
        "reserved_records": len(reserved),
        "reference_groups": sorted(reference_groups),
        "reserved_groups": sorted(reserved_groups),
        "group_conflicts": group_conflicts,
        "matched_reserved_groups": matched_groups,
        "matches": sorted(matches, key=lambda m: (m["reserved_id"], m["reference_id"], m["kind"])),
        "candidate_limit_hits": candidate_limit_hits,
        "limitations": [
            "La ausencia de coincidencias no certifica independencia global.",
            "La búsqueda aproximada depende de los shingles y del límite de candidatos.",
            "Los grupos faltantes o etiquetas incorrectas no pueden detectarse desde el texto recibido.",
        ],
    }


def audit_files(reference_path: Path, reserved_path: Path, config: dict) -> dict:
    """Auditar dos JSONL locales; no descarga ni abre reservas por sí misma."""
    reference = load_jsonl(reference_path, source="reference", split="exposed",
                           group_field=config.get("group_field", "group"),
                           shingle_words=config["shingle_words"])
    reserved = load_jsonl(reserved_path, source="reserved", split="candidate",
                          group_field=config.get("group_field", "group"),
                          shingle_words=config["shingle_words"])
    report = audit_records(reference, reserved, config)
    report["inputs"] = {
        "reference": _fingerprint(reference_path),
        "reserved": _fingerprint(reserved_path),
    }
    return report


def verify_input_fingerprints(report: dict, reference_path: Path, reserved_path: Path) -> None:
    """Fallar si las entradas cambiaron desde la auditoría registrada."""
    expected = report.get("inputs", {})
    actual = {
        "reference": _fingerprint(reference_path),
        "reserved": _fingerprint(reserved_path),
    }
    if expected != actual:
        raise ValueError("Las entradas cambiaron desde la auditoría; repetir el cruce")


def prepare_opening(config: dict, manifest: dict, *, opened_by: str,
                    opened_at: str) -> dict:
    """Crear el recibo de apertura antes de leer una reserva.

    Esta operación no lee ni descarga el corpus. Requiere autorización explícita
    y un manifiesto con fuentes, grupos, bytes y hashes ya preparados.
    """
    validate_config(config)
    if not config.get("authorization_required"):
        raise ValueError("La apertura requiere authorization_required=true")
    if config.get("reserved", {}).get("open") is not True:
        raise PermissionError("La apertura no está autorizada en la configuración")
    if not isinstance(opened_by, str) or not opened_by.strip():
        raise ValueError("opened_by es obligatorio")
    if not isinstance(opened_at, str) or not opened_at.strip():
        raise ValueError("opened_at es obligatorio")
    for field in ("corpus", "manifest_sha256", "sources", "groups", "bytes"):
        if field not in manifest:
            raise ValueError(f"Falta {field!r} en el manifiesto de reserva")
    if not manifest["sources"] or not manifest["groups"]:
        raise ValueError("El manifiesto debe identificar fuentes y grupos candidatos")
    return {
        "version": VERSION,
        "status": "opened",
        "corpus": manifest["corpus"],
        "manifest_sha256": manifest["manifest_sha256"],
        "sources": sorted(map(str, manifest["sources"])),
        "groups": sorted(map(str, manifest["groups"])),
        "bytes": manifest["bytes"],
        "opened_by": opened_by,
        "opened_at": opened_at,
        "purpose": "confirmation",
    }


def save_opening_receipt(path: Path, receipt: dict) -> str:
    """Guardar el recibo de apertura sin documentos ni texto."""
    required = {"version", "status", "corpus", "manifest_sha256", "sources",
                "groups", "bytes", "opened_by", "opened_at", "purpose"}
    if set(receipt) != required:
        raise ValueError("Recibo de apertura incompleto")
    text = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_report(path: Path, report: dict) -> str:
    """Guardar el informe sin texto de corpus y devolver su SHA-256."""
    clean = {key: value for key, value in report.items() if key not in {"_shingles", "_normalized"}}
    text = json.dumps(clean, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _groups(records: list[dict]) -> set[str]:
    return {group for row in records for group in (row["group"], *row["original_groups"])}


def _fingerprint(path: Path) -> dict:
    path = Path(path)
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _match(candidate: dict, reference: dict, kind: str, score: float) -> dict:
    return {
        "kind": kind,
        "jaccard": score,
        "reserved_id": candidate["id"],
        "reference_id": reference["id"],
        "reserved_group": candidate["group"],
        "reference_group": reference["group"],
        "reserved_source": candidate["source"],
        "reference_source": reference["source"],
    }
