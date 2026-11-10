"""Ejecución de las celdas del barrido de escala, con reanudación y dos backends.

`torch`: entrena de verdad con `lm.train` (mismo modelo, inicialización por pieza,
muestreo secuencial por épocas completas y evaluación que en los pilotos). NO pudo
ejecutarse en la sesión en que se escribió (sin PyTorch): `survey.token_losses.evaluate_tokens`
verifica su BPB contra `lm.evaluate`, así que una discrepancia falla en voz alta;
aun así, correr primero una celda chica (`--limit 1` con el modelo `xs`).

`dry`: no entrena; escribe resultados sintéticos con el mismo formato en una carpeta
marcada `SYNTHETIC.json`, para probar el pipeline (ingesta, análisis, tablas).

Cada celda escribe, bajo `<salida>/<experimento>/<id>/`: `result.json` (métricas, procedencia
y configuración), `doc_bits.npz` (bits y bytes por documento y su grupo, para el
bootstrap) y, con `torch`, `model.pt` y `token_losses.npz`. Si `result.json` existe con la
misma configuración, la celda se omite; si existe con otra, falla; una corrida
interrumpida (hay `started.json` sin resultado) se archiva en `previous_attempts/` y se rehace.

Los datos de cada celda son un prefijo por documentos del train (anidado: ×1 ⊂ ×2 ⊂ ×4) y
fallan si el corpus no alcanza, para no entrenar en silencio con menos datos.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from . import bootstrap, tokenizers
from .io import read_documents
from .scale import MODEL_LADDER


def cell_id(cell: dict) -> str:
    return (f"{cell['grid']}__v{cell['vocab_size']}__{cell['model']}__x{cell['data_multiplier']}"
            f"__{cell['rule']}__s{cell['model_seed']}")


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def take_bytes(documents: list[str], groups: list, limit: int):
    """Mayor prefijo de documentos con a lo sumo `limit` bytes; falla si no hay datos suficientes."""
    chosen, used = 0, 0
    for text in documents:
        size = len(text.encode("utf-8"))
        if used + size > limit:
            break
        used += size
        chosen += 1
    if chosen == len(documents) and used < limit * 0.95:
        raise ValueError(f"El corpus tiene {used} bytes y la celda necesita {limit}: no alcanza")
    if chosen == 0:
        raise ValueError("El primer documento supera el límite de bytes")
    return documents[:chosen], groups[:chosen], used


def _prepare(path: Path, cell: dict, config: dict, *, backend: str, provenance: dict):
    result = path / "result.json"
    run_config = {k: config[k] for k in sorted(config) if k not in ("output_root",)}
    signature = fingerprint({"cell": cell, "config": run_config, "backend": backend, "provenance": provenance})
    if result.exists():
        saved = json.loads(result.read_text(encoding="utf-8"))
        if saved["signature"] != signature:
            raise ValueError(f"{path.name}: ya existe con otra configuración; usar otro experimento")
        return None, signature
    started = path / "started.json"
    if started.exists():
        archive = path / "previous_attempts"
        archive.mkdir(exist_ok=True)
        (archive / f"attempt_{len(list(archive.glob('*.json'))):03d}.json").write_bytes(started.read_bytes())
    path.mkdir(parents=True, exist_ok=True)
    started.write_text(json.dumps({"signature": signature, "cell": cell}), encoding="utf-8")
    return True, signature


def run_cell(cell: dict, config: dict, root: Path, *, backend: str = "torch") -> dict:
    """Ejecutar (o reanudar) una celda y devolver su resultado."""
    if backend not in ("torch", "dry"):
        raise ValueError("backend debe ser 'torch' o 'dry'")
    root = Path(root)
    if not config.get("train_path") or not config.get("dev_path"):
        raise ValueError("Definir train_path y dev_path en la configuración de escala: el corpus todavía no está elegido")
    input_paths = {"train": root / config["train_path"], "dev": root / config["dev_path"]}
    if backend == "torch":
        input_paths["tokenizer"] = root / config["tokenizer_dir"] / f"{cell['rule']}_{cell['vocab_size']}.json"
    provenance = {"inputs": {name: hashlib.sha256(p.read_bytes()).hexdigest() for name,p in input_paths.items()},
                  "code": {name: hashlib.sha256((Path(__file__).parent.parent / name).read_bytes()).hexdigest()
                           for name in ("lm.py", "survey/scale_run.py", "survey/token_losses.py", "survey/tokenizers.py")},
                  "python": platform.python_version(), "numpy": np.__version__}
    if backend == "torch":
        import torch
        provenance["torch"] = str(torch.__version__)
    path = root / config["output_root"] / cell_id(cell)
    todo, signature = _prepare(path, cell, config, backend=backend, provenance=provenance)
    if todo is None:
        return json.loads((path / "result.json").read_text(encoding="utf-8"))
    model = MODEL_LADDER[cell["model"]]
    train_docs, train_groups = read_documents(root / config["train_path"], config.get("language"))
    dev_docs, dev_groups = read_documents(root / config["dev_path"], config.get("language"))
    if config.get("dev_max_bytes"):
        dev_docs, dev_groups, _ = take_bytes(dev_docs, dev_groups, config["dev_max_bytes"])
    docs, _, used = take_bytes(train_docs, train_groups, int(config["base_train_bytes"] * cell["data_multiplier"]))
    dev_sizes = np.array([len(t.encode("utf-8")) for t in dev_docs], dtype=np.int64)
    started = time.perf_counter()
    if backend == "dry":
        outcome = _dry(cell, config, dev_sizes, used)
    else:
        outcome = _torch(cell, config, root, path, docs, dev_docs, model)
    np.savez_compressed(path / "doc_bits.npz", bits=outcome["doc_bits"], bytes=dev_sizes,
                        group=np.array([str(g) for g in dev_groups]))
    result = {"signature": signature, "provenance": provenance, "synthetic": backend == "dry", "cell": cell, "model": model,
              "train_bytes_actual": used, "dev_documents": len(dev_docs),
              "metrics": {"bpb": float(outcome["doc_bits"].sum() / dev_sizes.sum()), "bytes": int(dev_sizes.sum()),
                          "loss_cv": outcome["loss_cv"], "tokens": outcome["tokens"]},
              "train": outcome["train"], "wall_seconds": time.perf_counter() - started}
    (path / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (path / "started.json").unlink(missing_ok=True)
    return result


def _dry(cell, config, dev_sizes, used) -> dict:
    """Resultado sintético determinista: mejora con modelo y datos, ruido por semilla y documento."""
    rng = np.random.default_rng(int(fingerprint([cell, "dry"])[:12], 16))
    width = MODEL_LADDER[cell["model"]]["width"]
    base = 3.2 - 0.0009 * math.sqrt(width) * 10 - 0.05 * math.log2(cell["data_multiplier"]) - 0.01 * math.log2(cell["vocab_size"])
    seed_effect = rng.normal(0, 0.01)
    difficulty = np.random.default_rng(12345).normal(0, 0.15, len(dev_sizes))
    bpb = base * np.exp(difficulty + seed_effect + rng.normal(0, 0.01, len(dev_sizes)))
    return {"doc_bits": bpb * dev_sizes, "loss_cv": 1.1, "tokens": int(dev_sizes.sum() / 3),
            "train": {"train_bytes": used, "train_flops": 0.0, "train_seconds": 0.0}}


def _torch(cell, config, root, path, docs, dev_docs, model) -> dict:
    import dataclasses

    import torch

    from .. import lm
    from . import token_losses

    torch.set_num_threads(config["threads"])
    tokenizer = tokenizers.load_tokenizer(root / config["tokenizer_dir"] / f"{cell['rule']}_{cell['vocab_size']}.json")
    if len(tokenizer.vocabulary) != cell["vocab_size"]:
        raise ValueError("El tokenizador cargado no tiene el vocabulario de la celda")
    if config.get("pretokenization") and tokenizer.pretokenization != config["pretokenization"]:
        raise ValueError("El esquema del tokenizador no coincide con el protocolo")
    if tokenizer.rule != cell["rule"]:
        raise ValueError("La regla del tokenizador no coincide con la celda")
    lengths = lm.token_byte_lengths(tokenizer)
    train_stream = tokenizers.encode_documents(tokenizer, docs)
    dev_stream = tokenizers.encode_documents(tokenizer, dev_docs)
    epoch_bytes = int(lengths[train_stream[1:]].sum())
    if epoch_bytes != sum(len(t.encode('utf-8')) for t in docs):
        raise AssertionError("La codificación no conserva los bytes de entrenamiento")
    if str(config["device"]).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    network_config = lm.GPTConfig(vocab_size=len(tokenizer.vocabulary) + 1, **model)
    network = lm.piece_initialized_gpt(network_config, tokenizer.vocabulary, cell["model_seed"]).to(config["device"])
    train_config = lm.TrainConfig(
        byte_budget=config["epochs"] * epoch_bytes, batch_size=config["batch_size"],
        learning_rate=config["learning_rates"][cell["model"]], warmup_fraction=config["warmup_fraction"],
        weight_decay=config["weight_decay"], evaluations=config["evaluations"], seed=cell["model_seed"],
        sampling="sequential_epochs")
    history = lm.train(network, train_stream, dev_stream, lengths, train_config, config["device"])
    records = token_losses.evaluate_tokens(network, dev_stream, lengths, config["batch_size"], config["device"], verify=True)
    token_losses.check_records(records, [len(t.encode("utf-8")) for t in dev_docs])
    token_losses.save_records(path / "token_losses.npz", records, cell=cell_id(cell))
    torch.save({"config": dataclasses.asdict(network.config), "state_dict": network.state_dict()}, path / "model.pt")
    bits, _ = bootstrap.per_document_bits(records, len(dev_docs))
    last = history[-1]
    if last["train_bytes"] != config["epochs"] * epoch_bytes:
        raise AssertionError("La corrida no cumplió la exposición a bytes declarada")
    return {"doc_bits": bits, "loss_cv": token_losses.loss_cv(records), "tokens": int(len(records["loss_bits"])),
            "train": {"train_bytes": last["train_bytes"], "train_flops": last["train_flops"], "train_seconds": last["seconds"],
                      "device": str(config["device"]), "torch": str(torch.__version__),
                      "device_name": torch.cuda.get_device_name() if str(config["device"]).startswith("cuda") else platform.processor(),
                      "peak_memory_bytes": int(torch.cuda.max_memory_allocated()) if str(config["device"]).startswith("cuda") else None,
                      "history": [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
                                  for row in history],
                      "checkpoint_sha256": hashlib.sha256((path / "model.pt").read_bytes()).hexdigest()}}
