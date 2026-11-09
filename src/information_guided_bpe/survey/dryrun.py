"""Datos sintéticos con el MISMO formato que los resultados reales, para probar el pipeline.

Genera bajo una carpeta de prueba (nunca bajo la del proyecto): `configs/stability_v1.json`,
manifiestos de datos v1 y v2, evaluaciones por grupo, resúmenes de entrenamiento y
un resumen de tokenizadores. Escribe `SYNTHETIC.json`, que hace que todas las filas
tidy salgan con `source=synthetic` (el escritor no permite mezclarlas con reales).

Sirve para verificar que el pipeline corre de punta a punta y para calibrar métodos.
Los números no significan nada sobre tokenizadores.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

VARIANTS = ("bpe", "bpe_a", "information", "cohesion", "random_s17", "random_s29", "random_s43")
CONDITIONS = (("GlobalVoices", "en"), ("GlobalVoices", "es"), ("Books", "en"), ("Books", "es"))
_GROUPS = {"Books": {"train": [f"Autor{i}" for i in range(6)], "signal_dev": ["Doyle"], "model_dev": ["Dumas"],
                     "confirmation": ["Verne"]},
           "GlobalVoices": {"train": [f"2014-{m:02d}" for m in range(1, 13)],
                            "signal_dev": [f"2015-{m:02d}" for m in range(1, 13)],
                            "model_dev": [f"2016-{m:02d}" for m in range(1, 13)],
                            "confirmation": [f"2017-{m:02d}" for m in range(1, 13)]}}


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def write_synthetic_project(root: Path, *, effects: dict | None = None, seed: int = 0, seed_sd: float = 0.01,
                            open_confirmation_for: tuple = ("GlobalVoices",)) -> dict:
    """Crear el árbol sintético. `effects`: razón verdadera por variante vs BPE (por defecto 1,0)."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    effects = {"information": 1.0, **(effects or {})}
    _write(root / "SYNTHETIC.json", {"synthetic": True, "warning": "Datos de prueba; no son resultados"})
    _write(root / "configs" / "stability_v1.json", {
        "experiment": "stability_v1", "reference_experiment": "replication_v3", "cohesion_experiment": "cohesion_v1",
        "conditions": [{"corpus": c, "language": l} for c, l in CONDITIONS], "historical_seeds": [0, 1, 2],
        "new_seeds": [3, 4, 5], "evaluation_splits": ["model_dev", "signal_dev"]})
    for corpus, groups in _GROUPS.items():
        folder = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices")
        _write(folder / "aligned_v1" / "manifest.json", {"corpus": corpus, "splits": {
            "train": {"sha256": "v1train", "groups": groups["train"][:3], "bytes": {"en": 262144, "es": 262144}},
            "validation": {"sha256": "v1val", "groups": groups["train"][3:4], "bytes": {"en": 32768, "es": 32768}}}})
        _write(folder / "iteration_v2" / "manifest.json", {
            "corpus": corpus, "previous_exposed_groups": groups["train"][:4],
            "splits": {name: {"sha256": f"{corpus}-{name}", "groups": g, "original_groups": g,
                              "bytes": {"en": 65536 if name != "train" else 1048576, "es": 65536 if name != "train" else 1048576}}
                       for name, g in groups.items()}})
        if corpus in open_confirmation_for:
            for language in ("en", "es"):
                _write(root / "outputs" / "iteration_v2" / corpus / language / "confirmation_opened.json", {"synthetic": True})
    base = {("GlobalVoices", "en"): 2.30, ("GlobalVoices", "es"): 2.20, ("Books", "en"): 2.45, ("Books", "es"): 2.35}
    for corpus, language in CONDITIONS:
        difficulty = {s: {g: math.exp(rng.normal(0, 0.15) - 0.01) for g in _GROUPS[corpus][s]} for s in ("model_dev", "signal_dev")}
        sizes = {s: {g: int(rng.integers(4000, 9000)) for g in _GROUPS[corpus][s]} for s in ("model_dev", "signal_dev")}
        tokenizer_effect = {v: math.exp(rng.normal(0, 0.003)) for v in VARIANTS}
        for variant in VARIANTS:
            for model_seed in range(6):
                historical = model_seed < 3
                origin = ("cohesion_v1" if variant == "cohesion" else "replication_v3") if historical else "stability_v1"
                seed_factor = math.exp(rng.normal(0, seed_sd) - seed_sd ** 2 / 2)
                splits = {}
                for split in ("model_dev", "signal_dev"):
                    groups, total_bits, total_bytes = [], 0.0, 0
                    for group in _GROUPS[corpus][split]:
                        bpb = (base[(corpus, language)] * difficulty[split][group] * tokenizer_effect[variant]
                               * effects.get(variant, 1.0) * seed_factor * math.exp(rng.normal(0, 0.003)))
                        size = sizes[split][group]
                        groups.append({"group": group, "bpb": bpb, "bytes": size, "tokens": int(size / 2.0),
                                       "loss": bpb * math.log(2) * 2.0, "loss_cv": 1.1})
                        total_bits += bpb * size
                        total_bytes += size
                    flow = total_bits / total_bytes
                    splits[split] = {"original_flow": {"bpb": flow, "bytes": total_bytes, "tokens": int(total_bytes / 2.0),
                                                       "loss": flow * math.log(2) * 2.0, "loss_cv": 1.1}, "groups": groups}
                name = f"{variant}_seed{model_seed}"
                _write(root / "outputs" / "stability_v1" / corpus / language / "evaluation" / name / "result.json",
                       {"signature": "synthetic", "corpus": corpus, "language": language, "variant": variant,
                        "seed": model_seed, "cohort": "históricas" if historical else "nuevas", "splits": splits})
                _write(root / "outputs" / origin / corpus / language / "models" / name / "summary.json", {
                    "history": [{"step": 1, "train_tokens": 1000, "train_bytes": 3145728, "train_flops": 3.0e9 * 1000,
                                 "seconds": 120.0 + float(rng.normal(0, 2)), "val_bpb": splits["model_dev"]["original_flow"]["bpb"]}]})
    rows = []
    for vocab in (512, 2048, 8192):
        for variant in ("bpe", "bpe_a", "information", "random_s17"):
            rows.append({"rule": variant, "vocabulary_size": vocab, "pretokenization": "whitespace",
                         "build_seconds_largest": 1.0, "tokens_per_byte": 0.5 - 0.00002 * vocab ** 0.5,
                         "bytes_per_token": 1 / (0.5 - 0.00002 * vocab ** 0.5), "information_cv": 0.9 + 0.1 * rng.random(),
                         "share_whitespace_tokens": 0.3, "share_whitespace_parts": 0.5,
                         "median_admissible": max(1, 300 - vocab // 40), "steps_with_single_candidate": int(vocab / 3)})
    _write(root / "outputs" / "pilot_tokenizers" / "summary.json", {"rows": rows, "alpha": 0.9})
    return {"root": str(root), "variants": list(VARIANTS), "conditions": [list(c) for c in CONDITIONS]}
