"""No inferioridad de exactitud entre dos tokenizadores (capacidades de #33 y #34).

El survey exige que la regla de información no degrade capacidades más allá de un
margen: BLiMP (> −2 puntos porcentuales) y reversión de cadenas (> −3 puntos). Este
módulo da la parte estadística común; los módulos `blimp` y `reversal` aportan los
vectores de aciertos por ítem.

Entrada: matrices (semillas × ítems) con aciertos en [0, 1] (0/1, o 0,5 para empates)
de la variante y de la referencia **sobre los mismos ítems y las mismas semillas**.

Estadístico: diferencia de exactitud (variante − referencia) en puntos porcentuales,
promediada sobre semillas. Intervalo: bootstrap cruzado (semillas e ítems o
conglomerados de ítems, como los paradigmas de BLiMP) e IC t entre semillas; el
intervalo de decisión es la unión de ambos (igual criterio conservador que
`bootstrap.assess_ratio`, notebook 17). Se declara no inferior solo si el límite
**inferior** del intervalo conservador queda por encima del margen.

Límites: con pocas semillas el remuestreo de semillas es burdo; el margen es una
decisión del protocolo, no se infiere de los datos; no inferior no significa igual.

`wilson_interval` y `beats_chance` sirven para el control de azar del piloto.
Solo NumPy.
"""

from __future__ import annotations

import math

import numpy as np

from . import bootstrap

_Z95 = 1.959963984540054


def _matrix(values, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] < 1 or not np.isfinite(matrix).all() or ((matrix < 0) | (matrix > 1)).any():
        raise ValueError(f"{name}: se requiere una matriz (semillas x ítems) finita con valores en [0, 1]")
    return matrix


def noninferiority_difference(correct_variant, correct_baseline, *, margin_pp: float, replicates: int = 10000,
                              confidence: float = 0.95, seed: int = 0, clusters=None,
                              chunk_cells: int = 4_000_000) -> dict:
    """Diferencia de exactitud (pp) variante − referencia con intervalo conservador y decisión.

    `clusters`: etiqueta de conglomerado por ítem (p. ej., el paradigma UID de BLiMP).
    Con conglomerados se remuestrean estos y se conservan sus ítems; sin ellos, cada
    ítem es su propio conglomerado. Los mismos ítems/conglomerados se sortean para
    ambas variantes (comparación pareada).
    """
    if margin_pp >= 0 or not math.isfinite(margin_pp):
        raise ValueError("margin_pp debe ser un número negativo (p. ej. -2.0)")
    if not 0 < confidence < 1 or replicates < 100:
        raise ValueError("Confianza en (0, 1) y al menos 100 réplicas")
    variant, baseline = _matrix(correct_variant, "variante"), _matrix(correct_baseline, "referencia")
    if variant.shape != baseline.shape:
        raise ValueError("Variante y referencia deben tener las mismas semillas e ítems")
    seeds, items = variant.shape
    labels = np.arange(items) if clusters is None else np.asarray(clusters)
    if labels.shape != (items,):
        raise ValueError("clusters debe tener una etiqueta por ítem")
    _, inverse = np.unique(labels, return_inverse=True)
    k = int(inverse.max()) + 1
    counts = np.bincount(inverse, minlength=k).astype(np.float64)
    diff = variant - baseline  # (semillas, ítems)
    sums = np.stack([np.bincount(inverse, weights=diff[s], minlength=k) for s in range(seeds)])  # (semillas, k)
    per_seed = 100.0 * diff.mean(axis=1)

    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    per_chunk = max(1, chunk_cells // (seeds * k))
    done = 0
    while done < replicates:
        size = min(per_chunk, replicates - done)
        picked_seeds = rng.integers(0, seeds, (size, seeds))
        picked = rng.integers(0, k, (size, 1, k))
        total = sums[picked_seeds[:, :, None], picked].sum(axis=2)       # (size, semillas)
        weight = counts[picked[:, 0, :]].sum(axis=1)[:, None]            # (size, 1)
        draws[done:done + size] = 100.0 * (total / weight).mean(axis=1)
        done += size
    alpha = (1 - confidence) / 2
    lower, upper = (float(x) for x in np.quantile(draws, [alpha, 1 - alpha]))
    result = {"mean_diff_pp": float(per_seed.mean()), "per_seed_diff_pp": per_seed.tolist(),
              "variant_accuracy": float(variant.mean()), "baseline_accuracy": float(baseline.mean()),
              "lower": lower, "upper": upper, "confidence": confidence, "replicates": replicates, "seed": seed,
              "n_seeds": seeds, "n_items": items, "n_clusters": k, "margin_pp": margin_pp, "warnings": []}
    if 2 <= seeds <= 31:
        t = bootstrap.seed_t_interval(per_seed.tolist(), 0.95)
        result["seed_t"] = t
        lo = min(lower, t["lower"])
        hi = max(upper, t["upper"])
    else:
        result["seed_t"], lo, hi = None, lower, upper
    result["conservative"] = {"lower": lo, "upper": hi, "noninferior": bool(lo > margin_pp)}
    result["noninferior"] = result["conservative"]["noninferior"]
    result["noninferior_bootstrap"] = bool(lower > margin_pp)
    if seeds < 5:
        result["warnings"].append(f"Solo {seeds} semilla(s): el remuestreo de semillas es burdo; mirar per_seed_diff_pp y seed_t.")
    if k < 30:
        result["warnings"].append(f"Solo {k} conglomerado(s): el percentil del bootstrap es inestable.")
    result["warnings"].append("No inferior no significa equivalente; el margen es una decisión del protocolo.")
    return result


def wilson_interval(successes: float, n: int, z: float = _Z95) -> tuple[float, float]:
    """Intervalo de Wilson para una proporción (acepta aciertos fraccionarios por empates)."""
    if n < 1 or not 0 <= successes <= n:
        raise ValueError("Se requiere n >= 1 y 0 <= aciertos <= n")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def beats_chance(correct, chance: float, *, margin: float, control_correct=None) -> dict:
    """¿Supera el modelo claramente el azar? Límite inferior de Wilson > azar + margen.

    `chance`: nivel de azar analítico (50 % en BLiMP por pares; ≈0 en reversión
    exacta). `control_correct`: aciertos de un control entrenado igual pero sin
    señal (respuestas permutadas); si se da, el umbral es el mayor entre `chance` y
    el límite superior de Wilson del control. `margin` es obligatorio: «claramente»
    es una decisión del protocolo y no hay valor por defecto.
    """
    if margin is None or not 0 <= margin < 1 or not 0 <= chance <= 1:
        raise ValueError("Declarar margin en [0, 1) y chance en [0, 1]")
    values = np.asarray(correct, dtype=np.float64).ravel()
    if values.size == 0 or ((values < 0) | (values > 1)).any():
        raise ValueError("correct debe tener aciertos en [0, 1]")
    low, high = wilson_interval(float(values.sum()), values.size)
    threshold = chance
    control = None
    if control_correct is not None:
        c = np.asarray(control_correct, dtype=np.float64).ravel()
        if c.size == 0 or ((c < 0) | (c > 1)).any():
            raise ValueError("control_correct debe tener aciertos en [0, 1]")
        control = {"accuracy": float(c.mean()), "wilson_upper": wilson_interval(float(c.sum()), c.size)[1]}
        threshold = max(threshold, control["wilson_upper"])
    return {"accuracy": float(values.mean()), "wilson_lower": low, "wilson_upper": high, "n": int(values.size),
            "chance": chance, "control": control, "threshold": threshold + margin, "margin": margin,
            "beats_chance": bool(low > threshold + margin)}
