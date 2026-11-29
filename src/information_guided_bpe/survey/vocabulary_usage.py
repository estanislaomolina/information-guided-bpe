"""Uso residual y concentración por fuente de un vocabulario BPE (#14).

Diagnóstico previo a decidir si conviene la extensión Scaffold-BPE + SA-BPE.
No construye tokenizadores ni entrena modelos: codifica un texto identificado
con un tokenizador ya construido y mide, para cada pieza, cuántas veces queda
como token propio, en cuántos grupos (hosts) y familias de fuente aparece y
cuánto se usa en desarrollo.

Criterios que se aproximan, ambos evaluados en el estado final del vocabulario:

- **Scaffold-BPE** (Lian et al., arXiv 2404.17808): una pieza es andamio si
  su frecuencia propia es menor que la del mejor par que todavía se podría
  unir (`f_cabeza`). Durante el entrenamiento original la condición se revisa
  después de cada unión y una pieza puede reactivarse; aquí solo se mira el
  final, sin reproducir ese camino. Las piezas básicas (los 256 bytes) nunca
  son andamio.
- **SA-BPE** (Chizhov et al., arXiv 2604.14053): puntúa la unión con
  F · log R · L, con R = repositorios y L = lenguajes donde aparece el par; un
  par de un solo repositorio vale cero. Adaptación operativa al corpus Dolma
  del proyecto: R = grupos (host y copias detectadas) y L = familia de fuente.
  Aquí se mide en cuántos grupos aparece cada pieza como token, no la
  puntuación de cada par en el momento de unirlo.

Son asociaciones descriptivas: una pieza rara o de un solo host no implica un
embedding mal entrenado ni una pérdida mayor.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from .pretokenization import pretokenize

BASE_PIECES = 256


def source_family(source: str) -> str:
    """`cc_en_head_0028` -> `cc_en_head`; `c4_0037` -> `c4` (se quita el índice del prefijo)."""
    match = re.fullmatch(r"(.+)_\d+", source)
    if match is None:
        raise ValueError(f"Fuente sin índice de prefijo: {source}")
    return match.group(1)


def read_sample(path: Path, language: str, limit: int) -> list[dict]:
    """Registros del mayor prefijo de documentos completos con a lo sumo `limit` bytes.

    Misma regla que `io.read_documents_prefix` (la que usa el constructor de
    tokenizadores), pero conserva grupo, host y familia de fuente de cada documento.
    """
    records, used = [], 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = row["texts"][language]
            size = len(text.encode("utf-8"))
            if used + size > limit:
                break
            records.append({"text": text, "group": row["group"], "host": row["host"],
                            "family": source_family(row["source"])})
            used += size
    if not records:
        raise ValueError("El primer documento supera el límite de bytes")
    return records


def _encoded_parts(tokenizer, records, scheme):
    """Codificación de cada bloque distinto una sola vez; devuelve el caché y los bloques por documento."""
    cache, per_document = {}, []
    for record in records:
        parts = Counter(pretokenize(record["text"], scheme))
        for part in parts:
            if part not in cache:
                cache[part] = tokenizer.encode_part(part)
        per_document.append(parts)
    return cache, per_document


def usage(tokenizer, records: list[dict], scheme: str) -> dict:
    """Frecuencia propia, grupos, familias y concentración de cada pieza en `records`.

    Devuelve arreglos indexados por id de pieza. `head_pair_frequency` es la
    frecuencia del par adyacente más frecuente dentro de un bloque, es decir,
    la unión que BPE haría a continuación.
    """
    size = len(tokenizer.vocabulary)
    families = sorted({record["family"] for record in records})
    family_index = {name: i for i, name in enumerate(families)}
    cache, per_document = _encoded_parts(tokenizer, records, scheme)
    counts = np.zeros(size, dtype=np.int64)
    by_family = np.zeros((size, len(families)), dtype=np.int64)
    group_counts = defaultdict(Counter)
    for record, parts in zip(records, per_document):
        local = Counter()
        for part, times in parts.items():
            for piece in cache[part]:
                local[piece] += times
        ids = np.fromiter(local.keys(), dtype=np.int64, count=len(local))
        values = np.fromiter(local.values(), dtype=np.int64, count=len(local))
        counts[ids] += values
        by_family[ids, family_index[record["family"]]] += values
        group_counts[record["group"]].update(local)
    groups = np.zeros(size, dtype=np.int64)
    top_group = np.zeros(size, dtype=np.int64)
    for local in group_counts.values():
        ids = np.fromiter(local.keys(), dtype=np.int64, count=len(local))
        values = np.fromiter(local.values(), dtype=np.int64, count=len(local))
        groups[ids] += 1
        top_group[ids] = np.maximum(top_group[ids], values)
    part_totals = Counter()
    for parts in per_document:
        part_totals.update(parts)
    pairs = Counter()
    for part, times in part_totals.items():
        encoded = cache[part]
        for pair in zip(encoded, encoded[1:]):
            pairs[pair] += times
    head = max(pairs.values()) if pairs else 0
    return {"counts": counts, "groups": groups, "top_group": top_group, "by_family": by_family,
            "families": families, "head_pair_frequency": int(head), "tokens": int(counts.sum()),
            "documents": len(records), "distinct_groups": len(group_counts)}


def merge_frequency(tokenizer) -> np.ndarray:
    """Frecuencia del par en el momento de crear cada pieza (0 para las piezas básicas)."""
    result = np.zeros(len(tokenizer.vocabulary), dtype=np.int64)
    for step in tokenizer.steps:
        result[step.token_id] = step.occurrences
    return result


def diagnose(tokenizer, train: dict, dev: dict) -> dict:
    """Resumen de uso residual y concentración, con los dos usos ya medidos."""
    learned = np.arange(len(tokenizer.vocabulary)) >= BASE_PIECES
    active = int(learned.sum())
    counts, dev_counts = train["counts"], dev["counts"]
    scaffold = learned & (counts < train["head_pair_frequency"])
    absorbed = learned & (counts == 0)
    single_group = learned & (train["groups"] == 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        top_share = np.where(counts > 0, train["top_group"] / counts, 0.0)
    concentrated = learned & (counts > 0) & (top_share > 0.5)
    single_family = learned & (counts > 0) & ((train["by_family"] > 0).sum(axis=1) == 1)
    dev_tokens = dev["tokens"]
    share = lambda mask: float(dev_counts[mask].sum() / dev_tokens)
    return {
        "vocabulary": len(tokenizer.vocabulary), "learned_pieces": active,
        "head_pair_frequency": train["head_pair_frequency"],
        "scaffold_pieces": int(scaffold.sum()), "scaffold_share_vocabulary": float(scaffold.sum() / active),
        "absorbed_pieces": int(absorbed.sum()),
        "single_group_pieces": int(single_group.sum()), "single_group_share_vocabulary": float(single_group.sum() / active),
        "concentrated_pieces": int(concentrated.sum()), "single_family_pieces": int(single_family.sum()),
        "unused_in_dev": int((learned & (dev_counts == 0)).sum()),
        "dev_tokens": dev_tokens,
        "dev_share_scaffold": share(scaffold), "dev_share_single_group": share(single_group),
        "dev_share_concentrated": share(concentrated),
        "masks": {"scaffold": scaffold, "single_group": single_group, "concentrated": concentrated,
                  "absorbed": absorbed},
    }
