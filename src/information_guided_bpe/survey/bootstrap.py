"""Bootstrap jerárquico con intervalo de confianza para la razón de BPB.

Regla de decisión del survey: la mejora de información contra BPE se considera
respaldada si el límite superior del IC del 95% de la razón información/BPE es
menor que 1; las no inferioridades se comprueban igual contra su margen
(p. ej. tokens por byte < 1,03).

Estadístico: razón de totales, Σ bits(variante) / Σ bits(base), sobre las mismas
semillas y las mismas unidades (documentos, o grupos si no hay más detalle).
Como ambas variantes se evalúan sobre los mismos bytes, equivale a la razón de BPB
y pondera las unidades por su tamaño (no es un promedio de razones por unidad).

Remuestreo (`scheme`):
- `crossed` (por defecto): semillas y unidades se sortean por separado y las
  mismas unidades se aplican a todas las semillas sorteadas, que es lo que ocurre
  de verdad (el conjunto de test es común a todas las semillas).
- `nested`: la lectura literal de "jerárquico": se sortean semillas con reposición y,
  dentro de cada semilla sorteada, unidades con reposición e independientes por semilla.
  Subestima la variación entre unidades (la promedia entre semillas aunque en la
  realidad es común): en la simulación del notebook 17 cubre ~75% cuando esa variación
  domina, contra ~93% del cruzado. Queda como sensibilidad.
Con `clusters` se agrega un nivel: semillas -> grupos (autor, fuente, familia de
copias) -> unidades dentro del grupo. Sin él, el IC solo captura variación entre
unidades y semillas, **no** entre grupos.

Límites que el resultado declara en `warnings`:
- con pocas semillas (3 en el survey) el remuestreo de semillas es burdo y el IC
  tiende a subestimar la variabilidad entre semillas: mirar `per_seed_ratio` y `seed_t_interval`;
- con un solo grupo (un autor en el desarrollo de Books) el intervalo refleja la
  variación entre fragmentos de ese grupo y no generaliza a otros autores.
Intervalo percentil; no corrige sesgo ni asimetría.

Solo NumPy.
"""

from __future__ import annotations

import math

import numpy as np

_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145,
         2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048,
         2.045, 2.042]  # t de Student bilateral al 95% para 1..30 grados de libertad


def _check(variant, baseline):
    variant, baseline = np.asarray(variant, dtype=np.float64), np.asarray(baseline, dtype=np.float64)
    if variant.ndim != 2 or variant.shape != baseline.shape:
        raise ValueError("Se requieren matrices (semillas x unidades) del mismo tamaño")
    if not (np.isfinite(variant).all() and np.isfinite(baseline).all()) or (variant < 0).any() or (baseline < 0).any():
        raise ValueError("Los bits deben ser finitos y no negativos")
    if baseline.sum() <= 0 or baseline.shape[1] == 0:
        raise ValueError("El total de la base debe ser positivo")
    return variant, baseline


def _two_level(variant, baseline, rng, replicates, scheme, chunk_cells):
    seeds, units = variant.shape
    out = np.empty(replicates)
    per_chunk = max(1, chunk_cells // (seeds * units))
    done = 0
    while done < replicates:
        size = min(per_chunk, replicates - done)
        drawn = rng.integers(0, seeds, (size, seeds))
        unit_shape = (size, seeds, units) if scheme == "nested" else (size, 1, units)
        picked = np.broadcast_to(rng.integers(0, units, unit_shape), (size, seeds, units))
        num = variant[drawn[:, :, None], picked].sum(axis=(1, 2))
        den = baseline[drawn[:, :, None], picked].sum(axis=(1, 2))
        out[done:done + size] = num / den
        done += size
    return out


def _three_level(variant, baseline, clusters, rng, replicates, scheme):
    seeds = variant.shape[0]
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]

    def draw():
        chosen = rng.integers(0, len(members), len(members))
        return np.concatenate([members[c][rng.integers(0, len(members[c]), len(members[c]))] for c in chosen])

    out = np.empty(replicates)
    for r in range(replicates):
        drawn = rng.integers(0, seeds, seeds)
        shared = draw() if scheme == "crossed" else None
        num = den = 0.0
        for s in drawn:
            picked = shared if shared is not None else draw()
            num += variant[s, picked].sum()
            den += baseline[s, picked].sum()
        out[r] = num / den
    return out


def hierarchical_bootstrap_ratio(bits_variant, bits_baseline, *, clusters=None, scheme: str = "crossed",
                                 replicates: int = 10000, confidence: float = 0.95, seed: int = 0,
                                 threshold: float = 1.0, min_clusters: int = 5, unit: str = "documento",
                                 chunk_cells: int = 4_000_000) -> dict:
    """IC de la razón variante/base y decisión `límite superior < threshold`.

    `bits_*`: matrices (semillas x unidades) de bits totales por unidad, con las
    mismas semillas y unidades en ambas. Para una medida determinista (tokens por
    byte de un tokenizador) usar una sola fila.
    `unit="grupo"` indica que cada columna ya es un grupo agregado: se remuestrean
    esos grupos, sin inventar un nivel de documentos que no está disponible.
    """
    if scheme not in ("nested", "crossed"):
        raise ValueError("scheme debe ser 'nested' o 'crossed'")
    if not 0 < confidence < 1 or replicates < 100:
        raise ValueError("Confianza en (0, 1) y al menos 100 réplicas")
    variant, baseline = _check(bits_variant, bits_baseline)
    seeds, units = variant.shape
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = _two_level(variant, baseline, rng, replicates, scheme, chunk_cells)
        n_clusters = units if unit == "grupo" else None
    else:
        clusters = np.asarray(clusters)
        if clusters.shape != (units,):
            raise ValueError("Se requiere un grupo por unidad")
        n_clusters = len(np.unique(clusters))
        draws = _three_level(variant, baseline, clusters, rng, replicates, scheme)
    alpha = (1 - confidence) / 2
    lower, upper = (float(x) for x in np.quantile(draws, [alpha, 1 - alpha]))
    per_seed = (variant.sum(axis=1) / baseline.sum(axis=1)).tolist()
    warnings = []
    if 1 < seeds < 5:
        warnings.append(f"Solo {seeds} semillas: el remuestreo de semillas es burdo y el IC tiende a subestimar "
                        "la variabilidad entre semillas; contrastar con per_seed_ratio y seed_t_interval.")
    if n_clusters is None:
        warnings.append("Sin etiquetas de grupos: el IC remuestrea unidades y semillas, "
                        "pero no estima un nivel adicional entre autores o fuentes.")
    elif n_clusters == 1:
        warnings.append("Un único grupo (p. ej. un autor): el IC refleja la variación entre fragmentos de ese grupo, "
                        "no entre autores o fuentes, y no generaliza a otros grupos.")
    elif n_clusters < min_clusters:
        warnings.append(f"Solo {n_clusters} grupos (< {min_clusters}): el nivel entre grupos del IC es poco fiable.")
    if units < 30:
        warnings.append(f"Solo {units} unidades ({unit}s): el percentil de un bootstrap con pocas unidades es inestable.")
    return {"ratio": float(variant.sum() / baseline.sum()), "lower": lower, "upper": upper, "confidence": confidence,
            "replicates": replicates, "scheme": scheme, "seed": seed, "n_seeds": seeds, "n_units": units,
            "unit": unit, "n_clusters": n_clusters, "per_seed_ratio": per_seed, "threshold": threshold,
            "supported": bool(upper < threshold), "warnings": warnings}


def seed_t_interval(per_seed_ratio, confidence: float = 0.95) -> dict:
    """IC t de la media de las razones por semilla (sensibilidad; solo 95%).

    Ignora la variación entre unidades: complementa al bootstrap, que sí la
    incluye pero trata mal pocas semillas.
    """
    if confidence != 0.95:
        raise ValueError("Solo está tabulado el 95%")
    values = np.asarray(per_seed_ratio, dtype=np.float64)
    if len(values) < 2 or len(values) - 1 > len(_T975):
        raise ValueError("Se requieren entre 2 y 31 semillas")
    half = _T975[len(values) - 2] * values.std(ddof=1) / math.sqrt(len(values))
    return {"mean": float(values.mean()), "lower": float(values.mean() - half), "upper": float(values.mean() + half),
            "seeds": len(values), "wins": int((values < 1).sum())}


def assess_ratio(bits_variant, bits_baseline, **options) -> dict:  # scheme="crossed" por defecto
    """Bootstrap + intervalo t entre semillas + intervalo conservador, con la decisión de cada uno.

    Con pocas semillas el bootstrap cubre menos que su nivel nominal (notebook 17:
    ~76% con 3 semillas cuando las semillas dominan la variación) y declara mejoras
    que no existen más seguido de lo esperado. El intervalo t
    entre semillas ignora la variación entre unidades pero sí tiene en cuenta que hay
    pocas semillas. El *conservador* es la unión de ambos (mínimo de los inferiores,
    máximo de los superiores): con el esquema cruzado cubrió 93-95% en los tres regímenes
    simulados (semillas dominan, documentos dominan, mixto). `decision_interval` lo
    recomienda cuando hay entre 2 y 9 semillas y el bootstrap cuando hay 10 o más.
    """
    result = hierarchical_bootstrap_ratio(bits_variant, bits_baseline, **options)
    result["seed_t"] = seed_t_interval(result["per_seed_ratio"]) if 2 <= result["n_seeds"] <= 31 else None
    if result["seed_t"]:
        lower, upper = min(result["lower"], result["seed_t"]["lower"]), max(result["upper"], result["seed_t"]["upper"])
    else:
        lower, upper = result["lower"], result["upper"]
    result["conservative"] = {"lower": lower, "upper": upper, "supported": bool(upper < result["threshold"])}
    result["decision_interval"] = "conservative" if 2 <= result["n_seeds"] < 10 else "bootstrap"
    result["decision_supported"] = (result["conservative"]["supported"] if result["decision_interval"] == "conservative"
                                    else result["supported"])
    return result


def minimum_detectable_ratio(seed_ratio_sd: float, seeds: int) -> float:
    """Umbral orientativo: razón media que deja el límite superior del IC t en 1.

    `seed_ratio_sd` es la desviación estándar de la razón variante/base entre
    semillas emparejadas (se estima con las corridas existentes; con 2 o más
    semillas). Se mantiene fija para calcular la semiamplitud t. No calcula poder
    con la incertidumbre del desvío ni incluye variación entre grupos; no garantiza
    50% de poder y no establece qué efectos quedan descartados por un resultado nulo.
    """
    if not 2 <= seeds <= 31 or seed_ratio_sd < 0:
        raise ValueError("Entre 2 y 31 semillas y desviación no negativa")
    return 1 - _T975[seeds - 2] * seed_ratio_sd / math.sqrt(seeds)


def per_document_bits(records: dict, documents: int) -> tuple[np.ndarray, np.ndarray]:
    """Bits y bytes por documento desde los registros por token (`survey.token_losses`)."""
    doc = records["doc"]
    bits = np.bincount(doc, weights=records["loss_bits"], minlength=documents)
    size = np.bincount(doc, weights=records["byte_end"] - records["byte_start"], minlength=documents)
    return bits, size


def matrices_from_tidy(rows, *, variant: str, baseline: str, corpus: str, language: str, split: str,
                       tokenizer_seed=None, vocab_size=None) -> dict:
    """Matrices (semillas x grupos) de bits por grupo desde el archivo tidy.

    Con grupos como unidades el IC solo puede reflejar variación entre grupos y
    semillas. Exige las mismas semillas, los mismos grupos y los mismos bytes en ambas.
    `tokenizer_seed` filtra solo la variante (los controles aleatorios tienen una por tokenizador).
    Previamente filtrar una única condición (experimento, modelo, datos y
    pretokenización); filas ambiguas se rechazan en lugar de sobreescribirse.
    """
    from . import tidy

    def collect(name, seed_filter=None):
        found = {}
        for metric in ("bpb", "bytes"):
            for row in tidy.select(rows, corpus=corpus, language=language, variant=name, split=split, metric=metric,
                                   level="model"):
                if row["group"] == tidy.ALL or (vocab_size is not None and row["vocab_size"] != vocab_size):
                    continue
                if seed_filter is not None and row["tokenizer_seed"] != seed_filter:
                    continue
                values = found.setdefault((row["model_seed"], row["group"]), {})
                if metric in values:
                    raise ValueError("Comparación ambigua: filtrar experimento, modelo, datos y pretokenización antes de armar matrices")
                values[metric] = row["value"]
        return {k: v for k, v in found.items() if len(v) == 2}

    a, b = collect(variant, tokenizer_seed), collect(baseline)
    if not a or a.keys() != b.keys():
        raise ValueError("Faltan semillas o grupos emparejados entre variante y base")
    seeds = sorted({s for s, _ in a})
    groups = sorted({g for _, g in a})
    if any((s, g) not in a for s in seeds for g in groups):
        raise ValueError("La grilla semillas x grupos está incompleta")
    for key in a:
        if a[key]["bytes"] != b[key]["bytes"]:
            raise ValueError(f"Distintos bytes entre variante y base en {key}")
    for group in groups:
        if len({a[(s, group)]["bytes"] for s in seeds}) != 1:
            raise ValueError(f"Distintos bytes entre semillas para el grupo {group}")
    to_bits = lambda d: np.array([[d[(s, g)]["bpb"] * d[(s, g)]["bytes"] for g in groups] for s in seeds])
    return {"variant": to_bits(a), "baseline": to_bits(b), "seeds": seeds, "groups": groups,
            "bytes": np.array([a[(seeds[0], g)]["bytes"] for g in groups])}


def simulate_bits(rng, *, seeds: int, units: int, ratio: float = 1.0, seed_sd: float = 0.01, doc_sd: float = 0.3,
                  interaction_sd: float = 0.02, noise_sd: float = 0.01, base_bpb: float = 2.0):
    """Datos sintéticos para calibrar el IC: devuelve (bits_variante, bits_base).

    Dificultad de documento común a ambas variantes y semillas, efecto de semilla
    por modelo, interacción documento x variante y ruido. Cada factor
    multiplicativo tiene media 1, de modo que la razón verdadera es `ratio`.
    """
    mean_one = lambda sd, shape: np.exp(rng.normal(0, sd, shape) - sd * sd / 2)
    size = rng.lognormal(math.log(2000), 0.5, units).round() + 1
    difficulty = mean_one(doc_sd, units)
    inter = mean_one(interaction_sd, units)
    base = size * base_bpb * difficulty * mean_one(seed_sd, (seeds, 1)) * mean_one(noise_sd, (seeds, units))
    variant = (size * base_bpb * difficulty * ratio * inter * mean_one(seed_sd, (seeds, 1))
               * mean_one(noise_sd, (seeds, units)))
    return variant, base
