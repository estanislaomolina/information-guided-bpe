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
- `sealed`: una reserva nunca abierta; es la única categoría elegible para un test final.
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


def burned_groups(ledger: dict, corpus: str, *, include_sealed: bool = False) -> set[str]:
    """Grupos (y sus copias originales) que ya no pueden ser un test final."""
    result = set()
    for entry in ledger["entries"]:
        if entry["corpus"] == corpus and (include_sealed or entry["status"] != "sealed"):
            result |= set(entry["groups"]) | set(entry["original_groups"])
    return result


def check_candidates(ledger: dict, corpus: str, groups, original_groups=()) -> dict:
    """Separar candidatos a test final en frescos y en conflicto, con la entrada que los quemó."""
    burned = burned_groups(ledger, corpus)
    fresh, conflicts = [], {}
    for group in sorted(set(map(str, groups))):
        hits = [f"{e['experiment']}/{e['split']} ({e['status']})" for e in ledger["entries"]
                if e["corpus"] == corpus and e["status"] != "sealed" and group in set(e["groups"]) | set(e["original_groups"])]
        (conflicts.__setitem__(group, hits) if hits else fresh.append(group))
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
    return ledger
