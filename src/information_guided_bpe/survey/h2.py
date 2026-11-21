"""Hipótesis 2: ¿la regla de información baja el CV de la pérdida por token? (#36)

El survey la plantea como análisis secundario: la reducción del CV de la
información por token (H1) se traslada a un menor coeficiente de variación de la
pérdida por token del modelo. El estadístico es la razón
`CV_pérdida(información) / CV_pérdida(BPE)`; menor que 1 es la dirección de H2.

Hasta ahora `loss_cv` se calculaba y se auditaba por modelo (`token_losses`,
`scale_audit`) pero no entraba en las tablas con intervalo. Este módulo agrega:

- `document_moments`: resumen aditivo por documento (n, Σp, Σp²) desde los
  registros por token. Como el CV se reconstruye con esos tres números, el
  bootstrap por documentos no necesita volver a leer pérdidas masivas.
- `assess_cv_ratio`: razón con bootstrap cruzado (documentos comunes a todas las
  semillas, semillas remuestreadas), IC t entre semillas e intervalo conservador,
  igual que `bootstrap.assess_ratio` para el BPB.
- `seed_ratio_summary`: resumen pareado por semilla desde valores por modelo (lo que
  hay en el archivo tidy), usado por `pipeline.analyze` para la tabla T2 de H2.

Límites que el resultado declara:

- El CV de la pérdida por token depende de cómo se segmenta: dos tokenizadores
  producen distinto número y tamaño de tokens, así que su CV no es comparable
  como propiedad del *modelo* sin más. Por eso H2 es secundaria: se interpreta junto
  con BPB, tokens por byte y las categorías de T3, no sola.
- Un CV menor no implica mejor BPB (notebooks 08-11 lo muestran en los datos
  históricos). Un resultado a favor de H2 sin mejora de BPB es descriptivo.
- Con tres semillas el bootstrap de semillas es burdo; por eso se reporta el
  intervalo conservador y se advierte (ver `bootstrap`).
- CV poblacional (`std` con ddof=0), idéntico a `token_losses.loss_cv`.

Solo NumPy.
"""

from __future__ import annotations

import numpy as np

from . import bootstrap


def document_moments(records: dict[str, np.ndarray], documents: int) -> np.ndarray:
    """Matriz (documentos x 3) con n tokens, Σ pérdida y Σ pérdida² en bits por documento."""
    doc, losses = records["doc"], np.asarray(records["loss_bits"], dtype=np.float64)
    n = np.bincount(doc, minlength=documents).astype(np.float64)
    s1 = np.bincount(doc, weights=losses, minlength=documents)
    s2 = np.bincount(doc, weights=losses * losses, minlength=documents)
    return np.stack([n, s1, s2], axis=1)


def cv_from_moments(moments: np.ndarray) -> np.ndarray:
    """CV poblacional desde (n, Σp, Σp²) en la última dimensión: sqrt(n·Σp²/Σp² − 1).

    Es la identidad del survey para la información, aplicada a la pérdida. El
    máximo con 0 absorbe el error de redondeo cuando todas las pérdidas son iguales.
    """
    m = np.asarray(moments, dtype=np.float64)
    n, s1, s2 = m[..., 0], m[..., 1], m[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.maximum(n * s2 / (s1 * s1) - 1.0, 0.0))


def _check(variant: np.ndarray, baseline: np.ndarray) -> None:
    if variant.ndim != 3 or variant.shape != baseline.shape or variant.shape[2] != 3:
        raise ValueError("Se requieren arreglos (semillas x documentos x 3) del mismo tamaño")
    if not (np.isfinite(variant).all() and np.isfinite(baseline).all()):
        raise ValueError("Los momentos deben ser finitos")
    if (variant[..., 0] < 0).any() or (baseline[..., 0] < 0).any():
        raise ValueError("Los conteos de tokens no pueden ser negativos")
    if (variant[:, :, 1].sum(axis=1) <= 0).any() or (baseline[:, :, 1].sum(axis=1) <= 0).any():
        raise ValueError("La pérdida total de cada semilla debe ser positiva")


def _draws(variant, baseline, rng, replicates, chunk_cells):
    seeds, docs = variant.shape[:2]
    out = np.empty(replicates)
    per_chunk = max(1, chunk_cells // (seeds * docs * 3))
    done = 0
    while done < replicates:
        size = min(per_chunk, replicates - done)
        picked_seeds = rng.integers(0, seeds, (size, seeds))
        picked_docs = rng.integers(0, docs, (size, 1, docs))  # los mismos documentos para todas las semillas
        sel_v = variant[picked_seeds[:, :, None], picked_docs].sum(axis=2)  # (size, seeds, 3)
        sel_b = baseline[picked_seeds[:, :, None], picked_docs].sum(axis=2)
        out[done:done + size] = (cv_from_moments(sel_v) / cv_from_moments(sel_b)).mean(axis=1)
        done += size
    return out


def assess_cv_ratio(moments_variant: np.ndarray, moments_baseline: np.ndarray, *, replicates: int = 10000,
                    confidence: float = 0.95, seed: int = 0, threshold: float = 1.0,
                    chunk_cells: int = 4_000_000) -> dict:
    """Razón de CV de pérdida variante/base con bootstrap cruzado e IC t entre semillas.

    `moments_*`: (semillas x documentos x 3) de `document_moments`, con las mismas
    semillas y documentos en ambas. Estadístico de cada réplica: media, sobre las
    semillas sorteadas, de CV_variante/CV_base (cada semilla se compara con su par).
    `decision_supported` usa el intervalo conservador (unión del bootstrap y el IC t),
    como en `bootstrap.assess_ratio`: la dirección de H2 se declara respaldada si su
    límite superior queda por debajo de `threshold`.
    """
    if not 0 < confidence < 1 or replicates < 100:
        raise ValueError("Confianza en (0, 1) y al menos 100 réplicas")
    variant, baseline = np.asarray(moments_variant, dtype=np.float64), np.asarray(moments_baseline, dtype=np.float64)
    _check(variant, baseline)
    seeds, docs = variant.shape[:2]
    per_seed = (cv_from_moments(variant.sum(axis=1)) / cv_from_moments(baseline.sum(axis=1)))
    rng = np.random.default_rng(seed)
    draws = _draws(variant, baseline, rng, replicates, chunk_cells)
    alpha = (1 - confidence) / 2
    lower, upper = (float(x) for x in np.quantile(draws, [alpha, 1 - alpha]))
    result = {"ratio_mean": float(per_seed.mean()), "per_seed_ratio": per_seed.tolist(), "lower": lower, "upper": upper,
              "confidence": confidence, "replicates": replicates, "seed": seed, "n_seeds": seeds, "n_documents": docs,
              "threshold": threshold, "supported_bootstrap": bool(upper < threshold), "warnings": []}
    if 2 <= seeds <= 31:
        t = bootstrap.seed_t_interval(per_seed.tolist(), confidence if confidence == 0.95 else 0.95)
        result["seed_t"] = t
        lo, hi = min(lower, t["lower"]), max(upper, t["upper"])
    else:
        result["seed_t"], lo, hi = None, lower, upper
    result["conservative"] = {"lower": lo, "upper": hi, "supported": bool(hi < threshold)}
    result["decision_supported"] = result["conservative"]["supported"]
    if seeds < 5:
        result["warnings"].append(f"Solo {seeds} semillas: el remuestreo de semillas es burdo; mirar per_seed_ratio y seed_t.")
    if docs < 30:
        result["warnings"].append(f"Solo {docs} documentos: el percentil del bootstrap es inestable.")
    result["warnings"].append("El CV de la pérdida depende de la segmentación; interpretar junto con BPB y tokens por byte.")
    return result


def seed_ratio_summary(variant_by_seed: dict, baseline_by_seed: dict) -> dict | None:
    """Razón de `loss_cv` pareada por semilla desde valores por modelo (sin intervalo por documentos).

    Devuelve `None` si no hay semillas comunes. Con 2 o más semillas agrega el IC t
    entre semillas y cuántas semillas bajan el CV. Describe solo variación entre
    semillas: no incluye la variación entre documentos (para eso, `assess_cv_ratio`).
    """
    seeds = sorted(set(variant_by_seed) & set(baseline_by_seed))
    if not seeds:
        return None
    ratios = [variant_by_seed[s] / baseline_by_seed[s] for s in seeds]
    row = {"seeds": len(seeds), "cv_variant": float(np.mean([variant_by_seed[s] for s in seeds])),
           "cv_baseline": float(np.mean([baseline_by_seed[s] for s in seeds])),
           "ratio_mean": float(np.mean(ratios)), "ratio_sd": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else None,
           "wins": int(sum(r < 1 for r in ratios))}
    if len(ratios) >= 2:
        t = bootstrap.seed_t_interval(ratios)
        row.update(t_lower=t["lower"], t_upper=t["upper"], supported=bool(t["upper"] < 1))
    return row
