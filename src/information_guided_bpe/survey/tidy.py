"""Archivo "tidy" de resultados: una fila por modelo × split × grupo × métrica.

Hoy cada etapa guarda sus resultados en su propia carpeta y formato
(`outputs/<experimento>/<corpus>/<idioma>/...`). Este módulo los lleva a una
sola tabla larga, de la que salen todas las tablas finales, y la valida:

    source, experiment, corpus, language, variant, tokenizer_seed, vocab_size,
    pretokenization, model_size, data_bytes, model_seed, cohort, level, split,
    group, metric, value

- `level`: `model` (evaluación o entrenamiento de un modelo) o `tokenizer`
  (métricas del tokenizador sin modelo, p. ej. bytes/token).
- `split`: `train`, `signal_dev`, `model_dev`, `confirmation` (o `dev` en el piloto de tokenizadores).
- `group`: `__all__` para el flujo completo del split; si no, el grupo (autor, mes).
- `source`: `real` o `synthetic`. Una tabla no puede mezclar ambas: los datos de
  prueba nunca deben contaminar resultados.

Solo biblioteca estándar. No modifica ningún archivo de `outputs/`; solo los lee.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re

COLUMNS = ("source", "experiment", "corpus", "language", "variant", "tokenizer_seed", "vocab_size",
           "pretokenization", "model_size", "data_bytes", "model_seed", "cohort", "level", "split",
           "group", "metric", "value")
_INTEGER = ("tokenizer_seed", "vocab_size", "data_bytes", "model_seed")
_REQUIRED = ("source", "experiment", "corpus", "language", "variant", "level", "split", "group", "metric")
_IDENTITY = tuple(c for c in COLUMNS if c not in ("value", "cohort"))
ALL = "__all__"

METRICS = {
    "bpb": "bits por byte (evaluación)", "loss": "pérdida media por token (nats)",
    "loss_cv": "CV de la pérdida por token", "tokens": "tokens predichos", "bytes": "bytes predichos",
    "train_bytes": "bytes vistos en entrenamiento", "train_tokens": "tokens vistos en entrenamiento",
    "train_flops": "FLOPs de entrenamiento", "train_seconds": "segundos de entrenamiento",
    "bpb_final_monitor": "BPB del último monitoreo durante el entrenamiento",
    "tokens_per_byte": "tokens por byte del tokenizador", "bytes_per_token": "bytes por token",
    "information_cv": "CV de la información por token (H1)", "share_whitespace_tokens": "fracción de tokens de espacios",
    "share_whitespace_parts": "fracción de bloques de espacios", "median_admissible": "mediana de candidatos admisibles",
    "steps_with_single_candidate": "pasos con un único candidato", "build_seconds": "segundos de construcción",
}
_CATEGORY_METRIC = re.compile(r"^(bpb|bytes|bits)@[\w.-]+$")


def make_row(**values) -> dict:
    unknown = set(values) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Columnas desconocidas: {sorted(unknown)}")
    row = {column: values.get(column) for column in COLUMNS}
    row.setdefault("group", ALL)
    row["group"] = row["group"] if row["group"] is not None else ALL
    return row


def validate_rows(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No hay filas")
    sources = {row["source"] for row in rows}
    if len(sources) > 1:
        raise ValueError(f"No se pueden mezclar fuentes {sorted(sources)} en una tabla")
    if sources - {"real", "synthetic"}:
        raise ValueError("source debe ser 'real' o 'synthetic'")
    seen = {}
    for row in rows:
        for column in _REQUIRED:
            if row.get(column) in (None, ""):
                raise ValueError(f"Falta {column} en {row}")
        if row["metric"] not in METRICS and not _CATEGORY_METRIC.match(row["metric"]):
            raise ValueError(f"Métrica desconocida: {row['metric']}")
        if row["level"] not in ("model", "tokenizer"):
            raise ValueError(f"Nivel desconocido: {row['level']}")
        value = row["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Valor no finito: {row}")
        key = tuple(row[c] for c in _IDENTITY)
        if key in seen:
            raise ValueError(f"Fila duplicada: {dict(zip(_IDENTITY, key))}")
        seen[key] = True


def write_tidy(path: Path, rows: list[dict]) -> str:
    """Validar y escribir (orden determinista) con un esquema al lado. Devuelve el SHA-256."""
    validate_rows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = lambda r: tuple("" if r[c] is None else str(r[c]) for c in COLUMNS[:-1])
    ordered = sorted(rows, key=key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in ordered:
            writer.writerow(["" if row[c] is None else (repr(float(row[c])) if c == "value" else row[c]) for c in COLUMNS])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".schema.json").write_text(json.dumps(
        {"columns": list(COLUMNS), "rows": len(ordered), "source": ordered[0]["source"], "sha256": digest,
         "identity": list(_IDENTITY), "metrics": METRICS}, ensure_ascii=False, indent=2), encoding="utf-8")
    return digest


def read_tidy(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Columnas distintas del esquema tidy")
        for raw in reader:
            row = {c: (None if raw[c] == "" else raw[c]) for c in COLUMNS}
            for c in _INTEGER:
                row[c] = None if row[c] is None else int(row[c])
            row["value"] = float(row["value"])
            rows.append(row)
    validate_rows(rows)
    return rows


def select(rows: list[dict], **filters) -> list[dict]:
    """Filtrar por igualdad; un valor lista/tupla/set significa "uno de"."""
    def keep(row):
        for column, wanted in filters.items():
            ok = row[column] in wanted if isinstance(wanted, (list, tuple, set, frozenset)) else row[column] == wanted
            if not ok:
                return False
        return True
    return [row for row in rows if keep(row)]


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_variant(name: str) -> tuple[str, int | None]:
    """`random_s17` / `random_17` / `random17` -> ('random', 17); el resto no tiene semilla de tokenizador."""
    match = re.fullmatch(r"(random)[_s-]*(\d+)", name)
    return (name, None) if not match else (match.group(1), int(match.group(2)))


def _source_of(root: Path) -> str:
    marker = Path(root) / "SYNTHETIC.json"
    return "synthetic" if marker.exists() else "real"


def ingest_stability(root: Path, config_path: Path, *, vocab_size: int = 512, pretokenization: str = "whitespace",
                     model_size: str = "xs") -> list[dict]:
    """Evaluaciones y entrenamientos de un experimento de estabilidad, sin modificarlos.

    Recorre `outputs/<experimento>/<corpus>/<idioma>/evaluation/<variante>_seed<semilla>/result.json`
    (descubre variantes por carpeta, no por una lista fija) y, de cada modelo, el
    `summary.json` en la ruta que usa `stability._model_path` (históricas en el
    experimento de referencia o en el de cohesión; nuevas en el propio).
    """
    root, config = Path(root), _json(config_path)
    source = _source_of(root)
    experiment = config["experiment"]
    rows = []
    for condition in config["conditions"]:
        corpus, language = condition["corpus"], condition["language"]
        base = root / "outputs" / experiment / corpus / language / "evaluation"
        for directory in sorted(base.glob("*_seed*")) if base.exists() else []:
            result_path = directory / "result.json"
            if not result_path.exists():
                continue
            result = _json(result_path)
            name, seed = directory.name.rsplit("_seed", 1)
            seed = int(seed)
            variant, tokenizer_seed = parse_variant(name)
            identity = dict(source=source, experiment=experiment, corpus=corpus, language=language,
                            variant=name if tokenizer_seed is None else variant, tokenizer_seed=tokenizer_seed,
                            vocab_size=vocab_size, pretokenization=pretokenization, model_size=model_size,
                            model_seed=seed, cohort=result.get("cohort"), level="model")
            for split, value in result["splits"].items():
                for metric in ("bpb", "loss", "loss_cv", "tokens", "bytes"):
                    if metric in value["original_flow"]:
                        rows.append(make_row(**identity, split=split, group=ALL, metric=metric, value=value["original_flow"][metric]))
                for group in value["groups"]:
                    for metric in ("bpb", "loss", "loss_cv", "tokens", "bytes"):
                        if metric in group:
                            rows.append(make_row(**identity, split=split, group=str(group["group"]), metric=metric, value=group[metric]))
            historical = seed in config["historical_seeds"]
            origin = (config["cohesion_experiment"] if name == "cohesion" else config["reference_experiment"]) if historical else experiment
            summary_path = root / "outputs" / origin / corpus / language / "models" / f"{name}_seed{seed}" / "summary.json"
            if summary_path.exists():
                last = _json(summary_path)["history"][-1]
                for metric, key in (("train_bytes", "train_bytes"), ("train_tokens", "train_tokens"),
                                    ("train_flops", "train_flops"), ("train_seconds", "seconds"),
                                    ("bpb_final_monitor", "val_bpb")):
                    if key in last:
                        rows.append(make_row(**identity, split="train" if metric.startswith("train") else "model_dev",
                                             group=ALL, metric=metric, value=last[key]))
    return rows


def ingest_pilot_summary(path: Path, *, experiment: str, corpus: str, language: str, split: str = "dev",
                         source: str = "real") -> list[dict]:
    """Métricas de tokenizadores (sin modelo) de `scripts/build_pilot_tokenizers.py`."""
    summary = _json(path)
    rows = []
    for item in summary["rows"]:
        name = item["rule"]
        variant, tokenizer_seed = parse_variant(name)
        identity = dict(source=source, experiment=experiment, corpus=corpus, language=language, variant=variant,
                        tokenizer_seed=tokenizer_seed, vocab_size=item["vocabulary_size"],
                        pretokenization=item["pretokenization"], level="tokenizer", split=split, group=ALL)
        for metric, key in (("tokens_per_byte", "tokens_per_byte"), ("bytes_per_token", "bytes_per_token"),
                            ("information_cv", "information_cv"), ("share_whitespace_tokens", "share_whitespace_tokens"),
                            ("share_whitespace_parts", "share_whitespace_parts"),
                            ("median_admissible", "median_admissible"),
                            ("steps_with_single_candidate", "steps_with_single_candidate"),
                            ("build_seconds", "build_seconds_largest")):
            if item.get(key) is not None:
                rows.append(make_row(**identity, metric=metric, value=item[key]))
    return rows


def rows_from_records(records: dict, identity: dict, *, split: str, group: str = ALL) -> list[dict]:
    """Métricas de un modelo desde sus registros por token (`survey.token_losses`)."""
    import numpy as np

    bits, size = records["loss_bits"], records["byte_end"] - records["byte_start"]
    losses = bits  # el CV no depende de la escala
    values = {"bpb": float(bits.sum() / size.sum()), "tokens": float(len(bits)), "bytes": float(size.sum()),
              "loss_cv": float(losses.std() / losses.mean())}
    return [make_row(**identity, level="model", split=split, group=group, metric=m, value=v) for m, v in values.items()]


def rows_from_categories(by_category: dict, identity: dict, *, split: str) -> list[dict]:
    """Salida de `categories.aggregate_by_category` -> filas `bpb@categoria`, `bytes@categoria`."""
    rows = []
    for name, value in by_category.items():
        if value["bytes"]:
            rows.append(make_row(**identity, level="model", split=split, group=ALL, metric=f"bpb@{name}", value=value["bpb"]))
            rows.append(make_row(**identity, level="model", split=split, group=ALL, metric=f"bytes@{name}", value=float(value["bytes"])))
    return rows
