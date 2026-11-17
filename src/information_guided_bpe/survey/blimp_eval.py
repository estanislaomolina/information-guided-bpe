"""Protocolo de puntuación de pares sintácticos compatible con BLiMP.

Este módulo prepara carga, normalización y agregación. No descarga datasets
ni anuncia una exactitud que no haya sido medida.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Iterable


PairScorer = Callable[[dict], tuple[float, float]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config: dict) -> None:
    if config.get("version") != 1:
        raise ValueError("Versión de BLiMP desconocida")
    if config.get("unit") not in ("pair", "sentence"):
        raise ValueError("La unidad debe ser pair o sentence")
    if not config.get("dataset_sha256"):
        raise ValueError("Se requiere un campo hash de dataset")
    if config.get("margin_points", -100) < 0:
        raise ValueError("El margen no puede ser negativo")


def load_pairs(path: Path) -> list[dict]:
    """Cargar pares JSONL con campos sentence_good/sentence_bad y subprueba."""
    pairs = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("sentence_good", "sentence_bad", "subtest"):
                if not isinstance(row.get(field), str) or not row[field]:
                    raise ValueError(f"{path}:{line_number}: falta o es inválido {field}")
            pairs.append(row)
    if not pairs:
        raise ValueError("El archivo BLiMP no contiene pares")
    return pairs


def freeze_dataset(path: Path, config: dict) -> dict:
    """Congelar el dataset local antes de permitir evaluación final."""
    expected = config.get("dataset_sha256")
    if expected in (None, "", "pending"):
        raise ValueError("No se puede congelar: falta SHA-256 del dataset")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("El dataset cambió respecto de la versión configurada")
    if config.get("final_test_split") in (None, "", "pending"):
        raise ValueError("No se puede congelar: falta el split final")
    if config.get("development_split") in (None, "", "pending"):
        raise ValueError("No se puede congelar: falta el split de desarrollo")
    return {"path": str(path), "sha256": actual,
            "development_split": config["development_split"],
            "final_test_split": config["final_test_split"]}


def score_pair(pair: dict, scorer: PairScorer) -> dict:
    """Puntuar un par sin desempate; empates quedan explícitamente neutros."""
    good, bad = scorer(pair)
    if not all(math.isfinite(v) for v in (good, bad)):
        raise ValueError("Las puntuaciones deben ser finitas")
    outcome = 1 if good > bad else (0.5 if good == bad else 0)
    return {
        "subtest": pair["subtest"],
        "good_score": good,
        "bad_score": bad,
        "correct": outcome,
        "tie": good == bad,
    }


def aggregate(results: Iterable[dict]) -> dict:
    """Exactitud global y por subprueba, con conteo de empates."""
    rows = list(results)
    by_subtest = defaultdict(list)
    for row in rows:
        by_subtest[row["subtest"]].append(row)
    subtests = {}
    for name, subrows in sorted(by_subtest.items()):
        subtests[name] = {
            "pairs": len(subrows),
            "accuracy": sum(r["correct"] for r in subrows) / len(subrows),
            "ties": sum(r["tie"] for r in subrows),
        }
    return {
        "pairs": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
        "ties": sum(r["tie"] for r in rows),
        "subtests": subtests,
    }


def difference(left: dict, right: dict) -> dict:
    """Diferencia por semilla/subprueba sin inferir significancia."""
    if set(left["subtests"]) != set(right["subtests"]):
        raise ValueError("Las subpruebas deben coincidir")
    subtests = {}
    for name in sorted(left["subtests"]):
        subtests[name] = {
            "information_minus_bpe": left["subtests"][name]["accuracy"]
                                     - right["subtests"][name]["accuracy"]
        }
    return {
        "pairs": (left["pairs"], right["pairs"]),
        "information_minus_bpe": left["accuracy"] - right["accuracy"],
        "subtests": subtests,
    }


def save_report(path: Path, report: dict) -> str:
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return sha256_file(path)
