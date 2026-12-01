"""Evaluación de sintaxis con pares mínimos (BLiMP) para comparar tokenizadores (#33).

El survey pide que información no pierda más de 2 puntos porcentuales de exactitud en
BLiMP frente a BPE. Cada ítem es un par (oración gramatical, oración agramatical); el
modelo acierta si asigna **mayor probabilidad a la gramatical**.

Decisiones de este módulo (propuestas, a fijar en el protocolo #15):

- **Puntaje principal: bits totales de la oración** (−log₂ P de la cadena completa, sumando
  todos sus tokens tras un BOS). Es la probabilidad de la misma cadena UTF-8, así que es
  comparable entre tokenizadores sin renormalizar; es el criterio habitual de BLiMP.
- **Sensibilidad: bits por byte.** Los dos miembros de un par pueden diferir en largo; el
  puntaje total favorece a la oración más corta. Se informa también la exactitud con
  bits/byte para ver si el resultado depende de eso.
- Un empate exacto cuenta 0,5 y se informa su fracción.
- Una oración más larga que el contexto del modelo **falla** (no se trunca): truncar sesgaría
  el puntaje de forma distinta según el tokenizador.
- **Piso por tokenizador.** El azar de BLiMP no es siempre 50 %: un modelo uniforme elige la oración con
  menos tokens (`token_count_control`). Se informa ese piso junto a la exactitud.
- Los datos de BLiMP **no están en el repositorio** (CC-BY 4.0, Warstadt et al. 2020). Se leen
  desde una carpeta local de archivos `.jsonl` y se registran sus hashes; este módulo no
  los descarga.

Límites: BLiMP es solo inglés y de oraciones cortas; los modelos `xs` del piloto pueden estar
cerca del azar (50 %), y entonces la comparación no discrimina; la exactitud de un tokenizador
puede depender de cómo segmenta las palabras de cada paradigma.

El puntuador del modelo (`gpt_scorer`) importa PyTorch solo al llamarlo.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

REQUIRED = ("sentence_good", "sentence_bad", "UID", "pairID")
Scorer = Callable[[Sequence[str]], np.ndarray]


def _files(path: Path) -> list[Path]:
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No hay archivos .jsonl en {path.name!r}")
    return files


def load_pairs(path: Path, *, allow_identical: bool = False) -> list[dict]:
    """Lee pares de un archivo o carpeta de `.jsonl` y valida el formato de BLiMP.

    Exige los campos `sentence_good`, `sentence_bad`, `UID` y `pairID`; cadenas no
    vacías; `(UID, pairID)` único. Orden determinista: por archivo y línea.
    Por defecto rechaza oraciones idénticas. El archivo oficial contiene esos
    casos: `allow_identical=True` los conserva y el puntuador registra empate
    (0,5), sin reparar textos ni elegir una etiqueta favorable.
    """
    pairs, seen = [], set()
    for file in _files(path):
        with file.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                missing = [k for k in REQUIRED if k not in row]
                if missing:
                    raise ValueError(f"{file.name}:{number}: faltan campos {missing}")
                good, bad = row["sentence_good"], row["sentence_bad"]
                if not (isinstance(good, str) and isinstance(bad, str) and good.strip() and bad.strip()):
                    raise ValueError(f"{file.name}:{number}: oraciones vacías o no textuales")
                if good == bad and not allow_identical:
                    raise ValueError(f"{file.name}:{number}: el par tiene oraciones idénticas")
                key = (row["UID"], str(row["pairID"]))
                if key in seen:
                    raise ValueError(f"{file.name}:{number}: (UID, pairID) repetido {key}")
                seen.add(key)
                pairs.append({"good": good, "bad": bad, "uid": row["UID"], "pair_id": str(row["pairID"]),
                              "field": row.get("field"), "term": row.get("linguistics_term")})
    if not pairs:
        raise ValueError("No se leyó ningún par")
    return pairs


def manifest(path: Path) -> dict:
    """Hash y conteo por archivo, para registrar qué versión de los datos se evaluó."""
    entries = {}
    for file in _files(path):
        data = file.read_bytes()
        entries[file.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                              "pairs": sum(1 for line in data.splitlines() if line.strip())}
    return {"files": entries, "total_pairs": sum(e["pairs"] for e in entries.values()),
            "paradigms": len(entries)}


def score_pairs(scorer: Scorer, pairs: Sequence[dict]) -> dict:
    """Bits totales de cada oración buena y mala (arreglos paralelos a `pairs`)."""
    good = np.asarray(scorer([p["good"] for p in pairs]), dtype=np.float64)
    bad = np.asarray(scorer([p["bad"] for p in pairs]), dtype=np.float64)
    if good.shape != (len(pairs),) or bad.shape != good.shape or not (np.isfinite(good).all() and np.isfinite(bad).all()):
        raise ValueError("El puntuador debe devolver un puntaje finito por oración")
    # El mismo texto tiene la misma probabilidad matemática. Conservar empate
    # aun si dos lotes distintos introducen una mínima diferencia numérica.
    identical = np.array([p["good"] == p["bad"] for p in pairs], dtype=bool)
    bad[identical] = good[identical]
    good_bytes = np.array([len(p["good"].encode("utf-8")) for p in pairs], dtype=np.float64)
    bad_bytes = np.array([len(p["bad"].encode("utf-8")) for p in pairs], dtype=np.float64)
    return {"bits_good": good, "bits_bad": bad, "bytes_good": good_bytes, "bytes_bad": bad_bytes}


def correct_vector(scores: dict, *, per_byte: bool = False) -> np.ndarray:
    """1 si la oración gramatical es más probable, 0 si no, 0,5 si hay empate exacto."""
    good, bad = scores["bits_good"], scores["bits_bad"]
    if per_byte:
        good, bad = good / scores["bytes_good"], bad / scores["bytes_bad"]
    return np.where(good < bad, 1.0, np.where(good == bad, 0.5, 0.0))


def summarize(pairs: Sequence[dict], scores: dict) -> dict:
    """Exactitud global, por paradigma y de sensibilidad (bits/byte); fracción de empates."""
    total, per_byte = correct_vector(scores), correct_vector(scores, per_byte=True)
    uids = np.array([p["uid"] for p in pairs])
    paradigms = {u: float(total[uids == u].mean()) for u in sorted(set(uids))}
    return {"pairs": len(pairs), "accuracy": float(total.mean()), "accuracy_per_byte": float(per_byte.mean()),
            "tie_fraction": float((scores["bits_good"] == scores["bits_bad"]).mean()),
            "paradigm_accuracy": paradigms, "paradigm_macro_accuracy": float(np.mean(list(paradigms.values()))),
            "chance": 0.5, "length_bias": float((scores["bytes_good"] < scores["bytes_bad"]).mean()
                                                - (scores["bytes_good"] > scores["bytes_bad"]).mean())}


def token_count_control(tokenizer, pairs: Sequence[dict]) -> np.ndarray:
    """Aciertos de un modelo **uniforme**: gana la oración con menos tokens (empate 0,5).

    Un modelo sin entrenar asigna casi el mismo costo a cada token, así que su «exactitud» no
    es 50 %: refleja cuántos tokens necesita cada miembro del par con ESE tokenizador. Es un
    piso por tokenizador, determinista y sin modelo, que hay que informar junto a la
    exactitud: si la de un modelo entrenado no lo supera con claridad, no hay evidencia de
    sintaxis aprendida, y si dos tokenizadores tienen pisos distintos, parte de su diferencia
    en BLiMP es segmentación y no lenguaje.
    """
    good = np.array([len(tokenizer.encode(p["good"])) for p in pairs])
    bad = np.array([len(tokenizer.encode(p["bad"])) for p in pairs])
    return np.where(good < bad, 1.0, np.where(good == bad, 0.5, 0.0))


def gpt_scorer(model, tokenizer, device: str = "cpu", batch_size: int = 64) -> Scorer:
    """Puntuador de bits totales con un `lm.GPT` y su tokenizador (`encode`, `vocabulary`).

    Cada oración se codifica como `[BOS] + tokens` y se suman las pérdidas de todos sus
    tokens (el BOS no se predice). El lote usa relleno con BOS a la derecha; la atención
    causal impide que ese relleno afecte a los objetivos reales, y el resultado es igual
    al de puntuar cada oración sola (se comprueba en el notebook 27).
    """
    import torch
    from torch.nn import functional as F

    bos = len(tokenizer.vocabulary)
    context = model.config.context

    @torch.no_grad()
    def score(sentences: Sequence[str]) -> np.ndarray:
        sequences = [[bos] + list(tokenizer.encode(s)) for s in sentences]
        too_long = [i for i, s in enumerate(sequences) if len(s) - 1 > context]
        if too_long:
            raise ValueError(f"{len(too_long)} oración(es) exceden el contexto de {context} tokens (índice {too_long[0]})")
        was_training = model.training
        model.eval()
        out = np.empty(len(sequences))
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            width = max(len(sequences[i]) for i in idx)
            x = torch.full((len(idx), width), bos, dtype=torch.long)
            mask = torch.zeros((len(idx), width - 1), dtype=torch.bool)
            for row, i in enumerate(idx):
                x[row, :len(sequences[i])] = torch.tensor(sequences[i])
                mask[row, :len(sequences[i]) - 1] = True
            # La última pieza es objetivo, no entrada: con exactamente context
            # objetivos deben entrar BOS + las primeras context-1 piezas.
            logits = model(x[:, :-1].to(device)).float()
            losses = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten().to(device), reduction="none")
            losses = losses.view(len(idx), width - 1).cpu().double() * mask
            out[idx] = (losses.sum(dim=1) / math.log(2)).numpy()
        model.train(was_training)
        return out

    return score
