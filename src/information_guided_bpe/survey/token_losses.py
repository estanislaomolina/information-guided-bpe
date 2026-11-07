"""Pérdida por token con su rango de bytes (insumo de H4, correlaciones y la app).

`lm.evaluate` devuelve solo agregados (BPB, pérdida media, CV de la pérdida).
Para saber *dónde* mejora o empeora un tokenizador hace falta la pérdida de
cada token y a qué bytes del documento corresponde. Este módulo la produce sin
modificar `lm.py`: reproduce el mismo recorrido de ventanas (`lm.stream_batches`)
y el mismo cálculo (`cross_entropy` en float32, BOS excluido) y verifica que
la suma coincida con `lm.evaluate`.

Registros (un renglón por token predicho, en el orden del flujo):

- `token_id`, `doc` (índice del documento en la lista evaluada),
- `byte_start`, `byte_end`: rango [start, end) en bytes UTF-8 *dentro del documento*,
- `loss_bits`: pérdida del token en bits,
- `window_position`: posición dentro de la ventana de contexto (0 = sin contexto).
  Permite medir cuánto pesa el comienzo de ventana en el BPB de cada tokenizador.

`build_token_records` y las utilidades de agregación usan solo NumPy; solo
`evaluate_tokens` importa PyTorch, y lo hace al ser llamada.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def build_token_records(stream: np.ndarray, byte_lengths: np.ndarray, losses_nats: np.ndarray,
                        context: int) -> dict[str, np.ndarray]:
    """Alinear pérdidas con tokens y bytes.

    `losses_nats[j]` es la pérdida de predecir `stream[j + 1]` (longitud
    `len(stream) - 1`, con relleno posterior ya descartado). Se excluyen los
    objetivos BOS, que no tienen bytes ni cuentan en el BPB.
    """
    stream = np.asarray(stream)
    byte_lengths = np.asarray(byte_lengths)
    bos = len(byte_lengths) - 1
    if len(stream) < 2 or stream[0] != bos or len(losses_nats) != len(stream) - 1:
        raise ValueError("Se requiere un flujo con BOS inicial y una pérdida por objetivo")
    is_bos = stream == bos
    document = np.cumsum(is_bos) - 1
    lengths = byte_lengths[stream]
    end = np.cumsum(lengths)
    start = end - lengths
    base = start[is_bos]  # bytes consumidos antes de cada documento (BOS pesa cero)
    targets = stream[1:]
    keep = targets != bos
    doc = document[1:][keep]
    byte_start = (start[1:] - base[document[1:]])[keep]
    return {
        "token_id": targets[keep].astype(np.int32),
        "doc": doc.astype(np.int32),
        "byte_start": byte_start.astype(np.int64),
        "byte_end": (byte_start + lengths[1:][keep]).astype(np.int64),
        "loss_bits": (np.asarray(losses_nats, dtype=np.float64)[keep] / math.log(2)),
        "window_position": (np.arange(len(targets))[keep] % context).astype(np.int32),
    }


def check_records(records: dict[str, np.ndarray], document_bytes: list[int]) -> None:
    """Comprobar que los rangos de cada documento lo cubren exactamente, sin huecos ni solapes."""
    doc, start, end = records["doc"], records["byte_start"], records["byte_end"]
    if len(doc) and np.any(np.diff(doc) < 0):
        raise AssertionError("Los documentos deben aparecer en orden")
    if np.any(end <= start):
        raise AssertionError("Hay tokens sin bytes")
    covered = np.bincount(doc, weights=end - start, minlength=len(document_bytes)).astype(np.int64)
    if covered.tolist() != list(document_bytes):
        raise AssertionError("Los tokens no cubren los bytes de cada documento")
    same = doc[1:] == doc[:-1]
    if np.any(start[1:][same] != end[:-1][same]):
        raise AssertionError("Los rangos de un documento no son contiguos")
    first = np.r_[True, ~same]
    if np.any(start[first] != 0):
        raise AssertionError("El primer token de cada documento debe empezar en 0")


def bits_per_byte(records: dict[str, np.ndarray]) -> float:
    """BPB total; coincide con `lm.evaluate` sobre el mismo flujo."""
    return float(records["loss_bits"].sum() / (records["byte_end"] - records["byte_start"]).sum())


def loss_cv(records: dict[str, np.ndarray]) -> float:
    """CV de la pérdida por token (hipótesis 2); no depende de la escala (bits o nats)."""
    losses = records["loss_bits"]
    return float(losses.std() / losses.mean())


def evaluate_tokens(model, stream: np.ndarray, byte_lengths: np.ndarray, batch_size: int = 32,
                    device: str = "cpu", verify: bool = True) -> dict[str, np.ndarray]:
    """Pérdida por token de un modelo sobre un flujo, con la política de `lm.evaluate`.

    Con `verify=True` repite `lm.evaluate` y exige el mismo BPB (doble costo de
    inferencia); conviene dejarlo activo al menos una vez por modelo.
    """
    import torch
    from torch.nn import functional as F

    from .. import lm

    context = model.config.context
    bos = len(byte_lengths) - 1
    was_training = model.training
    model.eval()
    chunks = []
    try:
        with torch.no_grad():
            for x, targets in lm.stream_batches(stream, context, batch_size, bos):
                y = targets.flatten().to(device)
                loss = F.cross_entropy(model(x.to(device)).flatten(0, 1).float(), y, reduction="none")
                chunks.append(loss.cpu())
    finally:
        model.train(was_training)
    losses = torch.cat(chunks).double().numpy()[: len(stream) - 1]
    records = build_token_records(stream, byte_lengths, losses, context)
    if verify:
        reference = lm.evaluate(model, stream, byte_lengths, batch_size, device)
        mine = bits_per_byte(records)
        if not math.isclose(mine, reference["bpb"], rel_tol=1e-9, abs_tol=1e-12):
            raise AssertionError(f"El BPB por token ({mine}) no reproduce lm.evaluate ({reference['bpb']})")
        if len(records["loss_bits"]) != reference["tokens"]:
            raise AssertionError("Distinto número de tokens predichos que lm.evaluate")
        if int((records["byte_end"] - records["byte_start"]).sum()) != reference["bytes"]:
            raise AssertionError("Distinto número de bytes predichos que lm.evaluate")
        if not math.isclose(loss_cv(records), reference["loss_cv"], rel_tol=1e-6):
            raise AssertionError("El CV de la pérdida por token no reproduce lm.evaluate")
    return records


def save_records(path: Path, records: dict[str, np.ndarray], **metadata) -> None:
    """Guardar en .npz comprimido, con metadatos escalares (modelo, split, tokenizador...)."""
    np.savez_compressed(path, **records, **{f"meta_{key}": np.array(value) for key, value in metadata.items()})


def load_records(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    with np.load(path, allow_pickle=False) as data:
        records = {k: data[k] for k in data.files if not k.startswith("meta_")}
        metadata = {k[5:]: data[k].item() for k in data.files if k.startswith("meta_")}
    return records, metadata
