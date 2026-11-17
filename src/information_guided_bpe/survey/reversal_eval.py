"""Generador y métrica acotados para la tarea de reversión de cadenas.

El módulo prepara datos y define una línea base de azar. No ajusta ni
entrena modelos automáticamente.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random


def validate_config(config: dict) -> None:
    if config.get("version") != 1:
        raise ValueError("Versión de reversión desconocida")
    if config.get("unit") not in ("char", "byte"):
        raise ValueError("unit debe ser char o byte")
    if not config.get("alphabets"):
        raise ValueError("Se requiere al menos un alfabeto")
    if not 1 <= config.get("min_length", 0) <= config.get("max_length", 0):
        raise ValueError("Los límites de longitud son inválidos")
    if config.get("margin_points", -100) < 0:
        raise ValueError("El margen no puede ser negativo")
    if not config.get("seeds"):
        raise ValueError("Se requieren semillas")
    if not isinstance(config.get("train_fraction"), (int, float)):
        raise ValueError("train_fraction debe ser numérico")
    if not 0 < config["train_fraction"] < 1:
        raise ValueError("train_fraction debe estar entre 0 y 1")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _units(value: str, unit: str) -> list:
    if unit == "char":
        return list(value)
    return list(value.encode("utf-8"))


def generate_examples(config: dict) -> list[dict]:
    """Generar cadenas y objetivos con semillas separadas por familia."""
    validate_config(config)
    examples = []
    for seed in config["seeds"]:
        rng = random.Random(seed)
        for alphabet_name in sorted(config["alphabets"]):
            alphabet = config["alphabets"][alphabet_name]
            if not alphabet or not isinstance(alphabet, str):
                raise ValueError(f"Alfabeto inválido: {alphabet_name}")
            for length in range(config["min_length"], config["max_length"] + 1):
                text = "".join(rng.choice(alphabet) for _ in range(length))
                family = hashlib.sha256(
                    f"{seed}|{alphabet_name}|{length}|{text}".encode("utf-8")
                ).hexdigest()
                if config["unit"] == "char":
                    target = text[::-1]
                else:
                    raw = text.encode("utf-8")
                    target = raw[::-1].decode("utf-8", errors="ignore")
                examples.append({
                    "id": family,
                    "seed": seed,
                    "alphabet": alphabet_name,
                    "length": length,
                    "input": text,
                    "target": target,
                })
    return examples


def split_by_family(examples: list[dict], train_fraction: float,
                    seed: int = 20261117) -> tuple[list[dict], list[dict]]:
    """Separar por hash de familia, no por cadenas individuales relacionadas."""
    families = defaultdict(list)
    for example in examples:
        family = hashlib.sha256(
            f"{example['seed']}|{example['alphabet']}|{example['length']}|{example['id']}".encode()
        ).hexdigest()
        families[family].append(example)
    rng = random.Random(seed)
    names = list(families)
    rng.shuffle(names)
    cutoff = int(round(len(names) * train_fraction))
    cutoff = min(max(cutoff, 1), len(names) - 1) if len(names) > 1 else len(names)
    train_names = set(names[:cutoff])
    train = [row for name in train_names for row in families[name]]
    development = [row for name in names if name not in train_names for row in families[name]]
    return train, development


def exact_sequence_accuracy(predictions: list[str], targets: list[str],
                            unit: str = "char") -> float:
    """Coincidencia exacta por unidad de salida."""
    if len(predictions) != len(targets):
        raise ValueError("Predicciones y objetivos deben tener igual tamaño")
    if unit not in ("char", "byte"):
        raise ValueError("unit debe ser char o byte")
    correct = 0
    for prediction, target in zip(predictions, targets):
        left = _units(prediction, unit)
        right = _units(target, unit)
        correct += left == right
    return correct / len(targets) if targets else None


def random_baseline(examples: list[dict], unit: str = "char",
                    alphabet_size: int | None = None) -> float:
    """Límite de azar uniforme sobre el alfabeto observado por longitud."""
    if not examples:
        raise ValueError("Se necesita al menos un ejemplo")
    by_length = defaultdict(list)
    for example in examples:
        by_length[example["length"]].append(example)
    probabilities = []
    for length, rows in by_length.items():
        size = alphabet_size
        if size is None:
            alphabets = {row["alphabet"] for row in rows}
            if len(alphabets) != 1:
                raise ValueError("Cada longitud debe tener una sola familia de alfabeto")
            size = len(set("".join(row["input"] for row in rows)))
        probabilities.append((1 / (size ** length)) if size else 0)
    return sum(probabilities) / len(probabilities)


def margin_percentage(information_accuracy: float, bpe_accuracy: float) -> float:
    """Diferencia información menos BPE en puntos porcentuales."""
    if not 0 <= information_accuracy <= 1 or not 0 <= bpe_accuracy <= 1:
        raise ValueError("Las exactitudes deben estar entre 0 y 1")
    return (information_accuracy - bpe_accuracy) * 100


def write_jsonl(path: Path, examples: list[dict]) -> str:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return sha256_file(path)
