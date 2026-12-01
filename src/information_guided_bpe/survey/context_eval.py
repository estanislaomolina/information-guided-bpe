"""Evaluación con contexto comparable en bytes entre tokenizadores (#11).

La evaluación histórica (`lm.evaluate`, `token_losses.evaluate_tokens`) recorre
el flujo en ventanas de `context` tokens sin superposición y reinicia el
contexto en cada una. Cada objetivo recibe entre 0 y `context - 1` tokens de
contexto, y como dos tokenizadores segmentan distinto, el mismo byte cae en otra
posición de ventana y recibe otro contexto en bytes. El notebook 20 encontró
ese cambio de posición en los 63 fragmentos examinados.

Política `bytes(C)`, fijada antes de medir (notebook 22). Cada objetivo se
predice con el sufijo más largo de tokens anteriores del **mismo documento**
cuyos bytes no superan `C`, con a lo sumo `context` posiciones de entrada:

- si todo el prefijo del documento entra en `C` bytes, la entrada es BOS más el
  prefijo completo: ambos tokenizadores ven exactamente el mismo texto previo;
- si no, la entrada empieza a mitad del documento, sin BOS (como las ventanas
  históricas que empiezan a mitad de documento). Los bytes de contexto quedan
  en (C − ℓ, C], donde ℓ es el largo del primer token excluido: la diferencia
  entre tokenizadores está acotada por el largo de un token;
- si `context` posiciones no alcanzan a cubrir el objetivo en bytes (texto muy
  fragmentado), el tope en tokens manda; esos objetivos se marcan y se informan
  (`cap_binding`), no se descartan.

No reemplaza la evaluación histórica ni la invalida: es una sensibilidad.
Cada objetivo cuesta una pasada del modelo, así que se usa sobre muestras
acotadas de documentos.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np


def validate_context_config(config: dict) -> None:
    """Validar una política futura sin ejecutar pérdidas ni abrir test."""
    if config.get("version") != 1:
        raise ValueError("Versión de contexto desconocida")
    if config.get("reference_policy") != "historical_tokens":
        raise ValueError("La referencia debe conservar ventanas históricas por tokens")
    budgets = config.get("sensitivity_budgets_bytes")
    if budgets != sorted(set(budgets or [])) or not budgets or any(b < 1 for b in budgets):
        raise ValueError("Los presupuestos de contexto deben ser únicos, ordenados y positivos")
    if config.get("sample_documents") != 64:
        raise ValueError("Esta versión fija una muestra de 64 documentos")
    if config.get("sample_selection") != "sha256_salt":
        raise ValueError("La muestra debe seleccionarse por SHA-256 sin pérdidas")
    if config.get("split") != "model_dev" or config.get("test_allowed") is not False:
        raise ValueError("La sensibilidad solo se aplica a model_dev")
    if not isinstance(config.get("model_context"), int) or config["model_context"] < 1:
        raise ValueError("model_context debe ser positivo")


def select_documents(ids: list[str], count: int, salt: str) -> list[int]:
    """Índices de `count` documentos ordenados por SHA-256(salt, id).

    No depende de pérdidas ni del texto: se fija antes de medir y es
    reproducible a partir del identificador de cada documento.
    """
    if count < 1 or len(set(ids)) != len(ids):
        raise ValueError("Se requieren identificadores únicos y una cantidad positiva")
    key = lambda i: hashlib.sha256(f"{salt}\0{ids[i]}".encode("utf-8")).hexdigest()
    return sorted(sorted(range(len(ids)), key=key)[:count])


def byte_context_plan(stream: np.ndarray, byte_lengths: np.ndarray, target_bytes: int, context: int) -> dict:
    """Para cada objetivo no BOS, el inicio `j` de su entrada `stream[j:t]` y sus bytes de contexto.

    Solo usa la segmentación (no el modelo): permite registrar cobertura y
    límites de comparabilidad antes de medir pérdidas.
    Si el token anterior supera el presupuesto, no existe una entrada no vacía
    admisible: se rechaza el plan, en lugar de exceder bytes silenciosamente.
    """
    stream = np.asarray(stream, dtype=np.int64)
    byte_lengths = np.asarray(byte_lengths, dtype=np.int64)
    bos = len(byte_lengths) - 1
    if len(stream) < 2 or stream[0] != bos or target_bytes < 1 or context < 1:
        raise ValueError("Se requiere un flujo con BOS inicial, bytes objetivo y contexto positivos")
    n = len(stream)
    sizes = byte_lengths[stream]
    cumulative = np.concatenate([[0], np.cumsum(sizes)])
    doc_start = np.maximum.accumulate(np.where(stream == bos, np.arange(n), 0))
    targets = np.arange(1, n)[stream[1:] != bos]
    start = np.empty(len(targets), dtype=np.int64)
    cap = np.zeros(len(targets), dtype=bool)
    for index, t in enumerate(targets):
        first = doc_start[t]  # posición del BOS de su documento
        if cumulative[t] - cumulative[first] <= target_bytes:
            by_bytes = first  # todo el prefijo entra: BOS + prefijo completo
        else:
            # menor j dentro del documento (sin BOS) con bytes(stream[j:t]) <= target_bytes;
            # `cumulative` es no decreciente, así que basta una búsqueda binaria.
            by_bytes = max(first + 1, int(np.searchsorted(cumulative, cumulative[t] - target_bytes, side="left")))
            if by_bytes >= t:
                raise ValueError(
                    f"El token anterior al objetivo {t} supera el presupuesto de {target_bytes} bytes; "
                    "no hay contexto no vacío admisible. Aumentar el presupuesto."
                )
        by_tokens = t - context  # la entrada del modelo admite a lo sumo `context` posiciones
        cap[index] = by_tokens > by_bytes
        start[index] = max(by_bytes, by_tokens)
    context_bytes = cumulative[targets] - cumulative[start]
    return {"target": targets, "start": start, "context_tokens": targets - start,
            "context_bytes": context_bytes, "cap_binding": cap,
            "doc_prefix_bytes": cumulative[targets] - cumulative[doc_start[targets]]}


def byte_context_losses(model, stream: np.ndarray, byte_lengths: np.ndarray, target_bytes: int, *,
                        batch_size: int = 256, device: str = "cpu") -> dict[str, np.ndarray]:
    """Pérdida en bits de cada objetivo con la política `bytes(target_bytes)`.

    Las entradas de distinto largo se rellenan a la derecha: con atención causal
    el relleno posterior no afecta la última posición real, cuyo logit predice
    el objetivo. Devuelve los registros alineados al documento (como
    `token_losses`) más el plan de contexto.
    """
    import torch
    from torch.nn import functional as F

    context = model.config.context
    plan = byte_context_plan(stream, byte_lengths, target_bytes, context)
    stream = np.asarray(stream, dtype=np.int64)
    bos = len(byte_lengths) - 1
    losses = np.empty(len(plan["target"]), dtype=np.float64)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for first in range(0, len(losses), batch_size):
                chunk = slice(first, first + batch_size)
                starts, ends = plan["start"][chunk], plan["target"][chunk]
                width = int((ends - starts).max())
                inputs = np.full((len(starts), width), bos, dtype=np.int64)
                for row, (j, t) in enumerate(zip(starts, ends)):
                    inputs[row, : t - j] = stream[j:t]
                logits = model(torch.from_numpy(inputs).to(device))
                last = torch.from_numpy(ends - starts - 1).to(device)
                picked = logits[torch.arange(len(starts), device=device), last].float()
                loss = F.cross_entropy(picked, torch.from_numpy(stream[ends]).to(device), reduction="none")
                losses[chunk] = loss.double().cpu().numpy()
    finally:
        model.train(was_training)
    is_bos = stream == bos
    document = np.cumsum(is_bos) - 1
    sizes = np.asarray(byte_lengths, dtype=np.int64)[stream]
    end = np.cumsum(sizes)
    begin = end - sizes
    base = begin[is_bos][document]
    targets = plan["target"]
    return {"token_id": stream[targets].astype(np.int32), "doc": document[targets].astype(np.int32),
            "byte_start": (begin - base)[targets], "byte_end": (end - base)[targets],
            "loss_bits": losses / math.log(2), "context_tokens": plan["context_tokens"],
            "context_bytes": plan["context_bytes"], "cap_binding": plan["cap_binding"],
            "doc_prefix_bytes": plan["doc_prefix_bytes"]}
