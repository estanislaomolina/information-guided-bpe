"""Planificación del barrido de escala (vocabulario, modelo y datos).

Las 168 corridas de los notebooks 06-11 usan vocabulario de 512, un Transformer
de 2 capas y ancho 128, y un train de hasta 1 MiB por idioma
(`train_max_bytes: 1048576` en `configs/iteration_v2.json`). Con 512 piezas la regla
de información casi no tiene margen de elección (notebook 09: un solo candidato
en 232 de 256 pasos), y el survey pide 16K/32K y modelos de ~100M. Este módulo
dimensiona el camino entre ambos sin entrenar nada: cuántos parámetros y FLOPs
tiene cada celda, cuántos bytes de corpus necesita y cuánto tardaría.

Las fórmulas de parámetros y FLOPs replican `lm.GPT` (`non_embedding_parameters`
y `train_flops_per_token`: Kaplan et al., 6N + 6·capas·contexto·ancho, con la
proyección de salida incluida en N). No se contrastaron con una instancia de
PyTorch en esta sesión: `scripts/plan_scale.py --check-torch` lo hace donde haya PyTorch.

Supuestos explícitos (cada uno es un parámetro, no un hecho):
- `tokens_per_param`: relación de tokens únicos por parámetro no embebido (heurística tipo
  Chinchilla, ~20). Sirve para marcar celdas con pocos datos, no para optimizar.
- `bytes_per_token`: por tamaño de vocabulario; usar los medidos con
  `scripts/build_pilot_tokenizers.py` sobre el corpus elegido.
- `flops_per_second`: FLOPs efectivos por segundo del equipo; medir con una corrida corta.

Solo biblioteca estándar.
"""

from __future__ import annotations

from itertools import product
import statistics

MODEL_LADDER = {
    "xs": {"layers": 2, "heads": 4, "width": 128, "context": 128},    # el de los pilotos 06-12
    "s": {"layers": 4, "heads": 4, "width": 256, "context": 256},
    "m": {"layers": 6, "heads": 6, "width": 384, "context": 256},
    "l": {"layers": 8, "heads": 8, "width": 512, "context": 512},
    "xl": {"layers": 12, "heads": 12, "width": 768, "context": 512},  # ~100M con vocabulario de 32K
}


def parameter_counts(model: dict, vocabulary_size: int) -> dict:
    """Parámetros de `lm.GPT`. `vocabulary_size` cuenta las piezas (el modelo agrega una fila de BOS)."""
    d, layers, context = model["width"], model["layers"], model["context"]
    if d % model["heads"]:
        raise ValueError("El ancho debe ser múltiplo de las cabezas")
    embedding = (vocabulary_size + 1) * d
    position = context * d
    # por bloque: 2 LayerNorm (peso y sesgo), qkv 3d², proyección d², MLP 8d²; más la LayerNorm final.
    non_embedding = layers * (12 * d * d + 4 * d) + 2 * d
    return {"embedding": embedding, "position": position, "non_embedding": non_embedding,
            "total": embedding + position + non_embedding}


def flops_per_token(model: dict, vocabulary_size: int) -> int:
    counts = parameter_counts(model, vocabulary_size)
    n = counts["non_embedding"] + (vocabulary_size + 1) * model["width"]
    return 6 * n + 6 * model["layers"] * model["context"] * model["width"]


def expand_grids(config: dict) -> list[dict]:
    """Celdas del barrido. Cada grilla puede combinar (producto) o emparejar (`pair_vocab_with_model`)
    vocabulario y modelo, p. ej. la diagonal 512/xs, 2K/s, 8K/m, 16K/l, 32K/xl."""
    cells = []
    for grid in config["grids"]:
        unknown = set(grid["models"]) - set(MODEL_LADDER)
        if unknown:
            raise ValueError(f"Modelos desconocidos: {sorted(unknown)}")
        pairs = (list(zip(grid["vocab_sizes"], grid["models"])) if grid.get("pair_vocab_with_model")
                 else list(product(grid["vocab_sizes"], grid["models"])))
        if grid.get("pair_vocab_with_model") and len(grid["vocab_sizes"]) != len(grid["models"]):
            raise ValueError(f"{grid['name']}: vocabularios y modelos deben tener el mismo largo para emparejar")
        for (vocab, model), multiplier, rule, seed in product(pairs, grid["data_multipliers"], grid["rules"], grid["seeds"]):
            cells.append({"grid": grid["name"], "vocab_size": vocab, "model": model, "data_multiplier": multiplier,
                          "rule": rule, "model_seed": seed})
    within = [(c["grid"], c["vocab_size"], c["model"], c["data_multiplier"], c["rule"], c["model_seed"]) for c in cells]
    if len(set(within)) != len(within):
        raise ValueError("Hay celdas duplicadas dentro de una grilla")
    unique, seen = [], {}
    for cell in cells:
        key = (cell["vocab_size"], cell["model"], cell["data_multiplier"], cell["rule"], cell["model_seed"])
        if key in seen:  # la misma corrida pedida por otra grilla se hace una sola vez
            others = [g for g in seen[key].get("also_in", "").split(",") if g] + [cell["grid"]]
            seen[key]["also_in"] = ",".join(sorted(set(others)))
            continue
        seen[key] = cell
        unique.append(cell)
    cells = unique
    return cells


def estimate(cell: dict, config: dict) -> dict:
    """Parámetros, datos, cómputo y tiempo estimado de una celda."""
    model = MODEL_LADDER[cell["model"]]
    vocab = cell["vocab_size"]
    counts = parameter_counts(model, vocab)
    bytes_per_token = config["bytes_per_token"][str(vocab)] if str(vocab) in config["bytes_per_token"] else None
    if bytes_per_token is None:
        raise ValueError(f"Falta bytes_per_token para el vocabulario {vocab}")
    train_bytes = config["base_train_bytes"] * cell["data_multiplier"]
    unique_tokens = train_bytes / bytes_per_token
    tokens_seen = unique_tokens * config["epochs"]
    flops = tokens_seen * flops_per_token(model, vocab)
    per_second = config.get("flops_per_second")
    target = config["tokens_per_param"] * counts["non_embedding"]
    return {**cell, "params_non_embedding": counts["non_embedding"], "params_total": counts["total"],
            "train_bytes": train_bytes, "unique_tokens": round(unique_tokens), "tokens_seen": round(tokens_seen),
            "tokens_per_param": unique_tokens / counts["non_embedding"],
            "bytes_needed_for_target": round(target * bytes_per_token), "enough_data": unique_tokens >= target,
            "train_flops": flops, "hours": None if not per_second else flops / per_second / 3600}


def plan(config: dict) -> list[dict]:
    return [estimate(cell, config) for cell in expand_grids(config)]


def corpus_requirements(config: dict) -> list[dict]:
    """Bytes de corpus que necesita cada modelo para llegar a `tokens_per_param`, por vocabulario."""
    rows = []
    for name, model in MODEL_LADDER.items():
        for vocab in config["vocab_sizes_for_requirements"]:
            counts = parameter_counts(model, vocab)
            bytes_per_token = config["bytes_per_token"][str(vocab)]
            rows.append({"model": name, "vocab_size": vocab, "params_non_embedding": counts["non_embedding"],
                         "bytes_needed": round(config["tokens_per_param"] * counts["non_embedding"] * bytes_per_token)})
    return rows


def saturation(tokenizer, thresholds=(2, 5, 10, 50)) -> list[dict]:
    """Hasta qué tamaño de vocabulario el corpus todavía sostiene fusiones frecuentes.

    Usa las frecuencias (`occurrences`) de las fusiones de un tokenizador
    entrenado con ese corpus (de BPE o BPE-A, que las eligen por frecuencia): cuando la
    mejor fusión disponible aparece menos de `t` veces, agregar piezas es agregar ruido.
    """
    rows = []
    for threshold in thresholds:
        index = next((i for i, step in enumerate(tokenizer.steps) if step.occurrences < threshold), len(tokenizer.steps))
        rows.append({"min_occurrences": threshold, "vocabulary_size": 256 + index,
                     "exhausted": index < len(tokenizer.steps)})
    return rows


def calibrate_flops_per_second(rows: list[dict]) -> float | None:
    """Mediana de FLOPs/s de las corridas del archivo tidy (None si no hay).

    Ojo: las corridas de los pilotos son en CPU con 2 hilos; no representan a una GPU.
    """
    flops = {tuple(r[c] for c in ("variant", "model_seed", "corpus", "language")): r["value"]
             for r in rows if r["metric"] == "train_flops" and r["level"] == "model"}
    seconds = {tuple(r[c] for c in ("variant", "model_seed", "corpus", "language")): r["value"]
               for r in rows if r["metric"] == "train_seconds" and r["level"] == "model"}
    rates = [flops[k] / seconds[k] for k in flops if k in seconds and seconds[k] > 0]
    return statistics.median(rates) if rates else None
