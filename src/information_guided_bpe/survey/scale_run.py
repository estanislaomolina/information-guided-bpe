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

Régimen grande (#13): el train se lee en streaming y se codifica por bloques en
`<salida>/<experimento>/_streams/` (uint16, compartido entre semillas y verificado por
hash al reutilizarlo). Una corrida interrumpida con estado guardado (`train_state.pt`)
y la misma firma se reanuda en vez de rehacerse. Las claves operativas
(`OPERATIONAL_KEYS`) no entran en la firma.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from . import bootstrap, tokenizers
from .io import iter_documents, read_documents
from .scale import MODEL_LADDER


# Claves que cambian cómo se ejecuta una celda pero no su resultado: quedan fuera
# de la firma para poder, por ejemplo, guardar estado más seguido al reanudar.
OPERATIONAL_KEYS = ("output_root", "checkpoint_seconds", "encode_block_tokens", "audit")
STATE_FILE = "train_state.pt"


def run_config(config: dict) -> dict:
    """Configuración que entra en la firma de una celda (sin claves operativas)."""
    return {k: config[k] for k in sorted(config) if k not in OPERATIONAL_KEYS}


def cell_id(cell: dict) -> str:
    return (f"{cell['grid']}__v{cell['vocab_size']}__{cell['model']}__x{cell['data_multiplier']}"
            f"__{cell['rule']}__s{cell['model_seed']}")


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha256(path: Path, block: int = 1 << 24) -> str:
    """SHA-256 por bloques: un train de varios GiB no se carga entero para hashearlo."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def prefix_size(texts, limit: int) -> tuple[int, int]:
    """(documentos, bytes) del mayor prefijo con a lo sumo `limit` bytes.

    Acepta un iterador: recorre solo lo necesario. Falla si el corpus se agota
    antes del 95% del límite, para no entrenar en silencio con menos datos, o si
    el primer documento ya lo supera.
    """
    chosen, used, exhausted = 0, 0, True
    for text in texts:
        size = len(text.encode("utf-8"))
        if used + size > limit:
            exhausted = False
            break
        used += size
        chosen += 1
    if exhausted and used < limit * 0.95:
        raise ValueError(f"El corpus tiene {used} bytes y la celda necesita {limit}: no alcanza")
    if chosen == 0:
        raise ValueError("El primer documento supera el límite de bytes")
    return chosen, used


def take_bytes(documents: list[str], groups: list, limit: int):
    """Mayor prefijo de documentos con a lo sumo `limit` bytes; falla si no hay datos suficientes."""
    chosen, used = prefix_size(documents, limit)
    return documents[:chosen], groups[:chosen], used


def encoded_train(root: Path, config: dict, tokenizer, tokenizer_sha: str, train_sha: str,
                  documents: int, text_bytes: int):
    """Flujo de train codificado por bloques y guardado en disco, reutilizable entre semillas.

    La clave incluye hashes de tokenizador y train, el prefijo y el formato: las
    tres semillas de una regla comparten el mismo archivo. Al reutilizarlo se
    rehashea completo y se comparan sus metadatos; un archivo alterado falla.
    """
    key = fingerprint({"format": tokenizers.STREAM_FORMAT, "tokenizer": tokenizer_sha, "train": train_sha,
                       "documents": documents, "text_bytes": text_bytes,
                       "pretokenization": tokenizer.pretokenization})
    folder = root / config["output_root"] / "_streams"
    path, sidecar = folder / f"{key}.bin", folder / f"{key}.json"
    started = time.perf_counter()
    if sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta["key"] != key or file_sha256(path) != meta["sha256"]:
            raise ValueError(f"Flujo codificado alterado: {path}")
        reused = True
    else:
        texts = itertools.islice(iter_documents(root / config["train_path"], config["language"]), documents)
        meta = {"key": key, **tokenizers.encode_to_file(tokenizer, texts, path,
                                                        block_tokens=config.get("encode_block_tokens", 1 << 20))}
        sidecar.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        reused = False
    if meta["documents"] != documents or meta["text_bytes"] != text_bytes:
        raise AssertionError("El flujo codificado no corresponde al prefijo de la celda")
    shown = path.relative_to(root) if path.is_relative_to(root) else path
    return tokenizers.open_stream(path, meta), {**meta, "path": str(shown), "reused": reused,
                                                "seconds": time.perf_counter() - started}


def peak_rss_bytes() -> int | None:
    """RSS pico del proceso (Linux informa KiB y macOS bytes); None si no se puede medir."""
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _prepare(path: Path, cell: dict, config: dict, *, backend: str, provenance: dict):
    result = path / "result.json"
    signature = fingerprint({"cell": cell, "config": run_config(config), "backend": backend, "provenance": provenance})
    if result.exists():
        saved = json.loads(result.read_text(encoding="utf-8"))
        if saved["signature"] != signature:
            raise ValueError(f"{path.name}: ya existe con otra configuración; usar otro experimento")
        return None, signature
    started = path / "started.json"
    if started.exists():
        previous = json.loads(started.read_text(encoding="utf-8"))
        if previous["signature"] == signature and (path / STATE_FILE).exists():
            return True, signature  # misma celda, mismos datos/código: reanudar desde el estado
        archive = path / "previous_attempts"
        archive.mkdir(exist_ok=True)
        name = f"attempt_{len(list(archive.glob('*.json'))):03d}"
        (archive / f"{name}.json").write_bytes(started.read_bytes())
        if (path / STATE_FILE).exists():  # estado de otra firma: se archiva, nunca se reutiliza
            (path / STATE_FILE).replace(archive / f"{name}_{STATE_FILE}")
    path.mkdir(parents=True, exist_ok=True)
    started.write_text(json.dumps({"signature": signature, "cell": cell}), encoding="utf-8")
    return True, signature


def run_cell(cell: dict, config: dict, root: Path, *, backend: str = "torch", should_stop=None) -> dict:
    """Ejecutar (o reanudar) una celda y devolver su resultado.

    Con `torch`, `should_stop(step)` permite cortar a tiempo: se guarda el
    estado en `train_state.pt` y se propaga `lm.TrainingInterrupted`; la
    próxima llamada con la misma firma continúa desde ahí. `checkpoint_seconds`
    en la configuración agrega guardados periódicos ante cortes no previstos.
    """
    if backend not in ("torch", "dry"):
        raise ValueError("backend debe ser 'torch' o 'dry'")
    root = Path(root)
    if not config.get("train_path") or not config.get("dev_path"):
        raise ValueError("Definir train_path y dev_path en la configuración de escala: el corpus todavía no está elegido")
    input_paths = {"train": root / config["train_path"], "dev": root / config["dev_path"]}
    if backend == "torch":
        input_paths["tokenizer"] = root / config["tokenizer_dir"] / f"{cell['rule']}_{cell['vocab_size']}.json"
    provenance = {"inputs": {name: file_sha256(p) for name, p in input_paths.items()},
                  "code": {name: file_sha256(Path(__file__).parent.parent / name)
                           for name in ("lm.py", "survey/scale_run.py", "survey/token_losses.py", "survey/tokenizers.py",
                                        "survey/io.py")},
                  "python": platform.python_version(), "numpy": np.__version__}
    if backend == "torch":
        import torch
        provenance["torch"] = str(torch.__version__)
    path = root / config["output_root"] / cell_id(cell)
    todo, signature = _prepare(path, cell, config, backend=backend, provenance=provenance)
    if todo is None:
        return json.loads((path / "result.json").read_text(encoding="utf-8"))
    model = MODEL_LADDER[cell["model"]]
    # El train se recorre en streaming: solo se cuenta el prefijo de la celda.
    # El desarrollo (MiB) sigue en memoria porque se necesitan sus grupos.
    train_documents, used = prefix_size(iter_documents(root / config["train_path"], config["language"]),
                                        int(config["base_train_bytes"] * cell["data_multiplier"]))
    dev_docs, dev_groups = read_documents(root / config["dev_path"], config.get("language"))
    if config.get("dev_max_bytes"):
        dev_docs, dev_groups, _ = take_bytes(dev_docs, dev_groups, config["dev_max_bytes"])
    dev_sizes = np.array([len(t.encode("utf-8")) for t in dev_docs], dtype=np.int64)
    started = time.perf_counter()
    if backend == "dry":
        outcome = _dry(cell, config, dev_sizes, used)
    else:
        outcome = _torch(cell, config, root, path, (train_documents, used, provenance["inputs"]), dev_docs, model,
                         should_stop)
    np.savez_compressed(path / "doc_bits.npz", bits=outcome["doc_bits"], bytes=dev_sizes,
                        group=np.array([str(g) for g in dev_groups]))
    result = {"signature": signature, "provenance": provenance, "synthetic": backend == "dry", "cell": cell, "model": model,
              "train_bytes_actual": used, "dev_documents": len(dev_docs),
              "metrics": {"bpb": float(outcome["doc_bits"].sum() / dev_sizes.sum()), "bytes": int(dev_sizes.sum()),
                          "loss_cv": outcome["loss_cv"], "tokens": outcome["tokens"]},
              "train": outcome["train"], "wall_seconds": time.perf_counter() - started}
    (path / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (path / "started.json").unlink(missing_ok=True)
    (path / STATE_FILE).unlink(missing_ok=True)  # el resultado y model.pt lo reemplazan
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


def _torch(cell, config, root, path, train, dev_docs, model, should_stop=None) -> dict:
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
    train_documents, used, inputs = train
    train_stream, stream_meta = encoded_train(root, config, tokenizer, inputs["tokenizer"], inputs["train"],
                                              train_documents, used)
    dev_stream = tokenizers.encode_documents(tokenizer, dev_docs)
    epoch_bytes = lm.stream_bytes(train_stream, lengths)
    if epoch_bytes != used:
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
    state_path = path / STATE_FILE
    resumed = state_path.exists()
    history = lm.train(network, train_stream, dev_stream, lengths, train_config, config["device"],
                       state_path=state_path, checkpoint_seconds=config.get("checkpoint_seconds"),
                       should_stop=should_stop)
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
                      # Con reanudación, los picos de memoria son los del último intento.
                      "peak_rss_bytes": peak_rss_bytes(), "resumed": resumed,
                      "train_stream": {k: stream_meta[k] for k in ("path", "sha256", "dtype", "tokens", "reused", "seconds")},
                      "history": [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
                                  for row in history],
                      "checkpoint_sha256": file_sha256(path / "model.pt")}}
