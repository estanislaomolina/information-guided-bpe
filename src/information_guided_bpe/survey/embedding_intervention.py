"""Intervenir embeddings de las piezas en que dos reglas de fusión difieren.

Pregunta: ¿el modelo depende de las piezas que solo existen bajo su regla
tanto como de piezas compartidas de igual frecuencia? Se perturban filas del
embedding y se mide el cambio de BPB, sin reentrenar.

Límites que el análisis debe declarar: la salida comparte pesos con el
embedding, así que perturbar una fila cambia la pieza como entrada y como
objetivo; el control iguala frecuencia de uso, no longitud ni contenido; y un
cambio de BPB mide dependencia del modelo ya entrenado, no calidad de la regla.
"""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np


def piece_sets(vocabulary: tuple[bytes, ...], other: tuple[bytes, ...]) -> dict[str, np.ndarray]:
    """IDs del primer vocabulario: piezas exclusivas y piezas que también están en el otro."""
    if len(set(vocabulary)) != len(vocabulary) or len(set(other)) != len(other):
        raise ValueError("Los vocabularios no deben repetir piezas")
    present = set(other)
    shared = np.array([i for i, piece in enumerate(vocabulary) if piece in present], dtype=np.int64)
    exclusive = np.array([i for i, piece in enumerate(vocabulary) if piece not in present], dtype=np.int64)
    return {"exclusive": exclusive, "shared": shared}


def matched_control(target: np.ndarray, pool: np.ndarray, counts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Una pieza del pool por cada pieza objetivo, sin repetir: frecuencia más cercana y, entre empates, longitud más cercana.

    Determinista: se recorren los objetivos de mayor a menor frecuencia (desempate
    por ID). Para cada uno se toma el conteo con piezas libres más cercano al suyo
    (ante igual distancia, el menor) y, dentro de ese conteo, la pieza de longitud
    en bytes más parecida (luego, menor ID). El desempate por longitud importa:
    con piezas raras hay muchos empates de conteo, y resolverlos por ID elegiría
    las piezas más antiguas del vocabulario, que no se parecen a las objetivo.
    El llamador decide qué entra al pool (por ejemplo, sin los 256 bytes base) y
    debe reportar la diferencia que queda. Emparejamiento voraz, no óptimo.
    """
    target, pool = np.asarray(target), np.asarray(pool)
    if len(pool) < len(target) or set(target.tolist()) & set(pool.tolist()):
        raise ValueError("El pool debe ser disjunto del objetivo y al menos igual de grande")
    free: dict[int, list[int]] = {}
    for piece in sorted(pool.tolist()):
        free.setdefault(int(counts[piece]), []).append(piece)
    levels = np.array(sorted(free))
    alive = np.ones(len(levels), dtype=bool)
    chosen = np.empty(len(target), dtype=np.int64)
    for slot in np.lexsort((target, -counts[target])):
        wanted = int(counts[target[slot]])
        position = int(np.searchsorted(levels, wanted))
        left, right = position - 1, position
        while left >= 0 and not alive[left]:
            left -= 1
        while right < len(levels) and not alive[right]:
            right += 1
        if left < 0:
            level = right
        elif right >= len(levels):
            level = left
        else:
            level = left if wanted - levels[left] <= levels[right] - wanted else right
        candidates = free[int(levels[level])]
        size = lengths[target[slot]]
        pick = min(candidates, key=lambda piece: (abs(int(lengths[piece]) - int(size)), piece))
        candidates.remove(pick)
        alive[level] = bool(candidates)
        chosen[slot] = pick
    return chosen


@contextmanager
def perturbed(model, ids: np.ndarray, kind: str, seed: int = 0):
    """Modificar temporalmente filas del embedding de tokens y restaurarlas al salir.

    `mean`: cada fila pasa a ser la media de todas las filas de piezas (sin BOS),
    lo que borra la identidad de la pieza. `shuffle`: las filas elegidas se
    permutan entre sí sin puntos fijos (desplazamiento cíclico de un orden
    aleatorio), lo que conserva normas y distribución pero asigna a cada pieza
    el vector de otra. Con pesos compartidos, la proyección de salida cambia igual.
    """
    import torch

    ids = np.asarray(ids, dtype=np.int64)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("IDs repetidos")
    weight = model.token_embedding.weight
    index = torch.as_tensor(ids, device=weight.device)
    original = weight.data[index].clone()
    try:
        with torch.no_grad():
            if kind == "mean":
                weight.data[index] = weight.data[:-1].mean(dim=0, keepdim=True).expand(len(ids), -1)
            elif kind == "shuffle":
                if len(ids) < 2:
                    raise ValueError("Permutar requiere al menos dos piezas")
                order = np.random.default_rng(seed).permutation(len(ids))
                source = np.empty(len(ids), dtype=np.int64)
                source[order] = np.roll(order, 1)
                weight.data[index] = original[torch.as_tensor(source, device=weight.device)]
            else:
                raise ValueError("Perturbación desconocida: " + kind)
        yield
    finally:
        with torch.no_grad():
            weight.data[index] = original


def stream_from_records(token_id: np.ndarray, doc: np.ndarray, bos: int) -> np.ndarray:
    """Reconstruir el flujo evaluado (BOS antes de cada documento) desde las pérdidas guardadas."""
    token_id, doc = np.asarray(token_id, dtype=np.int64), np.asarray(doc)
    if len(token_id) == 0 or len(token_id) != len(doc) or np.any(np.diff(doc) < 0):
        raise ValueError("Registros vacíos o documentos desordenados")
    starts = np.r_[0, np.flatnonzero(np.diff(doc)) + 1]
    return np.insert(token_id, starts, bos)
