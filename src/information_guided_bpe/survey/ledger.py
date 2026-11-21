"""Registro de particiones "quemadas": qué grupos ya se usaron y para qué.

El test final del survey se consulta una sola vez y debe ser de grupos que
ninguna etapa previa (entrenamiento, selección, pilotos) haya visto. El
registro se arma leyendo los manifiestos de `data/*/*/manifest.json` y la
evidencia de apertura de reservas (`outputs/**/confirmation_opened.json`), y se
guarda como JSON versionable (sin texto de corpus, solo nombres de grupos).

Estados:
- `used`: grupos de entrenamiento.
- `burned`: grupos de desarrollo/selección o expuestos antes (v1): ya influyeron en decisiones.
- `opened`: una reserva que ya se abrió (aunque falte el resultado).
- `sealed`: reserva sin medición predictiva; el texto leído solo para integridad se registra aparte como opened/integrity_audit, con recibo explícito.
Un estado nunca retrocede: `sealed` puede pasar a `opened`, nunca al revés.

Los grupos se comparan también por `original_groups` (los componentes unidos por
copias exactas): un grupo nuevo con copias de uno viejo no es nuevo.

Solo biblioteca estándar. Solo lee `data/` y `outputs/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

VERSION = 1
_RANK = {"sealed": 0, "used": 1, "burned": 2, "opened": 3}
_SPLIT_STATUS = {"train": ("training", "used"), "validation": ("selection", "burned"),
                 "signal_dev": ("selection", "burned"), "model_dev": ("selection", "burned"),
                 "dev": ("selection", "burned")}


def empty() -> dict:
    return {"version": VERSION, "entries": []}


def _key(entry: dict) -> tuple:
    return (entry["corpus"], entry["experiment"], entry["split"], entry["purpose"])


def register(ledger: dict, *, corpus: str, experiment: str, split: str, purpose: str, status: str,
             groups, original_groups=(), sha256: str | None = None, bytes_: dict | None = None,
             evidence: str = "") -> dict:
    """Agregar o actualizar una entrada. El estado solo puede avanzar."""
    if status not in _RANK:
        raise ValueError(f"Estado desconocido: {status}")
    entry = {"corpus": corpus, "experiment": experiment, "split": split, "purpose": purpose, "status": status,
             "groups": sorted(map(str, groups)), "original_groups": sorted(map(str, original_groups)),
             "sha256": sha256, "bytes": bytes_ or {}, "evidence": evidence}
    for index, old in enumerate(ledger["entries"]):
        if _key(old) == _key(entry):
            if _RANK[old["status"]] > _RANK[status]:
                return old
            ledger["entries"][index] = entry
            return entry
    ledger["entries"].append(entry)
    return entry


def scan(root: Path, ledger: dict | None = None, manifests: tuple[str, ...] = ("data/*/*/manifest.json",)) -> dict:
    """Completar el registro con los manifiestos y la evidencia de reservas abiertas."""
    root = Path(root)
    ledger = ledger if ledger is not None else empty()
    for pattern in manifests:
        for path in sorted(root.glob(pattern)):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            experiment = path.parent.name
            corpus = manifest.get("corpus") or ("Books" if "books" in path.parent.parent.name else "GlobalVoices")
            for name, info in manifest.get("splits", {}).items():
                groups = info.get("groups") or info.get("groups_before_subsampling") or []
                original = info.get("original_groups") or []
                if name == "confirmation":
                    folder = root / "outputs" / experiment / corpus
                    opened = [str(p.relative_to(root)) for p in sorted(folder.glob("**/confirmation_opened.json"))] if folder.exists() else []
                    status, purpose = ("opened", "confirmation") if opened else ("sealed", "confirmation")
                    evidence = ", ".join(opened) or "sin confirmation_opened.json"
                elif name in _SPLIT_STATUS:
                    purpose, status = _SPLIT_STATUS[name]
                    evidence = str(path.relative_to(root))
                else:
                    continue
                register(ledger, corpus=corpus, experiment=experiment, split=name, purpose=purpose, status=status,
                         groups=groups, original_groups=original, sha256=info.get("sha256"),
                         bytes_=info.get("bytes"), evidence=evidence)
            exposed = manifest.get("previous_exposed_groups")
            if exposed:
                register(ledger, corpus=corpus, experiment=experiment, split="previous_exposed", purpose="exposed_earlier",
                         status="burned", groups=exposed, evidence=f"{path.relative_to(root)}: previous_exposed_groups")
    return ledger


def predictively_exposed(entry: dict) -> bool:
    """Distinguir apertura predictiva de integridad limitada predeclarada (#31).

    La excepción requiere propósito y restricciones explícitas. No vuelve a
    sellar reservas históricas ni permite usar texto para elegir modelos o
    hiperparámetros. Una entrada antigua/ambigua continúa considerándose expuesta.
    """
    if entry["status"] == "sealed":
        return False
    audit = entry.get("integrity_scope", {})
    digest = audit.get("predeclared_config_sha256", "")
    integrity_only = (entry.get("purpose") == "integrity_audit"
                      and audit.get("predictive_metrics_computed") is False
                      and audit.get("used_for_model_or_hyperparameter_selection") is False
                      and audit.get("text_opened_for_integrity") is True
                      and isinstance(digest, str) and len(digest) == 64
                      and all(c in "0123456789abcdef" for c in digest))
    return not integrity_only


def register_integrity_audit(ledger: dict, *, corpus: str, experiment: str, groups,
                             original_groups=(), config_sha256: str, evidence: str,
                             sha256: str | None = None, bytes_: dict | None = None) -> dict:
    """Registrar texto leído para integridad sin llamarlo test nunca leído.

    Mantiene status=opened y propósito separado. El recibo enlazado conserva
    fecha, autorización y filtros fijados antes de la apertura limitada.
    """
    if len(config_sha256) != 64 or any(c not in "0123456789abcdef" for c in config_sha256) or not evidence:
        raise ValueError("Se requiere configuración predeclarada y recibo de apertura")
    entry = register(ledger, corpus=corpus, experiment=experiment, split="integrity_audit",
                     purpose="integrity_audit", status="opened", groups=groups,
                     original_groups=original_groups, sha256=sha256, bytes_=bytes_, evidence=evidence)
    entry["integrity_scope"] = {"text_opened_for_integrity": True,
                                "predictive_metrics_computed": False,
                                "used_for_model_or_hyperparameter_selection": False,
                                "predeclared_config_sha256": config_sha256}
    return entry


def burned_groups(ledger: dict, corpus: str, *, include_sealed: bool = False) -> set[str]:
    """Grupos (y sus copias originales) que ya no pueden ser un test final."""
    result = set()
    for entry in ledger["entries"]:
        if entry["corpus"] == corpus and (include_sealed or predictively_exposed(entry)):
            result |= set(entry["groups"]) | set(entry["original_groups"])
    return result


def check_candidates(ledger: dict, corpus: str, groups, original_groups=()) -> dict:
    """Separar candidatos a test final en frescos y en conflicto, con la entrada que los quemó."""
    burned = burned_groups(ledger, corpus)
    fresh, conflicts = [], {}
    # Construir una vez el índice inverso: listas externas de decenas de miles
    # de grupos no deben volver a convertirse en sets por cada candidato.
    exposure = {}
    for entry in ledger["entries"]:
        if entry["corpus"] != corpus or not predictively_exposed(entry):
            continue
        label = f"{entry['experiment']}/{entry['split']} ({entry['status']})"
        for group in set(entry["groups"]) | set(entry["original_groups"]):
            exposure.setdefault(group, []).append(label)
    for group in sorted(set(map(str, groups))):
        if group in exposure:
            conflicts[group] = exposure[group]
        else:
            fresh.append(group)
    for group in sorted(set(map(str, original_groups)) & burned):
        conflicts.setdefault(f"(copia original) {group}", ["ya expuesto"])
    return {"fresh": fresh, "conflicts": conflicts}


def assert_unseen(ledger: dict, corpus: str, groups, original_groups=()) -> None:
    """Fallar si algún candidato a test final ya se usó."""
    result = check_candidates(ledger, corpus, groups, original_groups)
    if result["conflicts"]:
        detail = "; ".join(f"{g}: {', '.join(h)}" for g, h in sorted(result["conflicts"].items())[:8])
        raise ValueError(f"{corpus}: {len(result['conflicts'])} grupos ya usados ({detail})")


def consume(ledger: dict, *, corpus: str, experiment: str, groups, original_groups=(), evidence: str = "") -> dict:
    """Marcar una reserva como abierta ANTES de leerla, así una corrida interrumpida igual la quema."""
    assert_unseen(ledger, corpus, groups, original_groups)
    return register(ledger, corpus=corpus, experiment=experiment, split="final_test", purpose="confirmation",
                    status="opened", groups=groups, original_groups=original_groups, evidence=evidence)


def table(ledger: dict) -> list[dict]:
    return [{"corpus": e["corpus"], "experiment": e["experiment"], "split": e["split"], "purpose": e["purpose"],
             "status": e["status"], "groups": len(e["groups"]), "bytes_en": e["bytes"].get("en"),
             "bytes_es": e["bytes"].get("es")} for e in sorted(ledger["entries"], key=_key)]


def save(path: Path, ledger: dict) -> str:
    ledger = {"version": VERSION, "entries": sorted(ledger["entries"], key=_key)}
    text = json.dumps(ledger, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path: Path) -> dict:
    ledger = json.loads(Path(path).read_text(encoding="utf-8"))
    if ledger.get("version") != VERSION:
        raise ValueError("Versión de registro desconocida")
    # Los grupos extensos permanecen locales: la referencia exige hash y tamaño.
    # No se interpreta una referencia ausente como una lista vacía de grupos.
    for entry in ledger["entries"]:
        reference = entry.get("groups_reference")
        if reference:
            target = Path(path).parent / reference["path_relative_to_ledger"]
            raw = target.read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise ValueError("Hash de grupos externos incompatible")
            groups = json.loads(raw)
            if len(groups["groups"]) != reference["groups"]:
                raise ValueError("Cantidad de grupos externos incompatible")
            entry["groups"] = groups["groups"]
            entry["original_groups"] = groups["original_groups"]
    return ledger
