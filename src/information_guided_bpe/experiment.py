"""Baseline chico bilingüe: configuración y artefactos suficientes para repetir.

No ajusta hiperparámetros ni consulta test. Entrena un tokenizador independiente
por idioma solo sobre train. La señal de información se comparte al evaluar
ambos tokenizadores: cada comparación usa exactamente las mismas sorpresas.
"""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from .bpe import BPE
from .bpe_a import BPEA
from .bpe_information import BPEInformation
from .information import audit_type_approximation, crossfit_information, token_information_metrics
from .corpora import prepare_books, sha256
from .lm import GPT, GPTConfig, TrainConfig, encode_documents, token_byte_lengths, train

TOKENIZERS = {"bpe": BPE, "bpe_a": BPEA, "information": BPEInformation}


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _provenance(root: Path) -> dict:
    def git(*args):
        result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    return {
        "commit": git("rev-parse", "HEAD"), "working_tree_status": git("status", "--porcelain"),
        # Los hashes identifican también código nuevo que aún no está en HEAD.
        "source_sha256": {p.name: sha256(p) for p in sorted((root / "src/information_guided_bpe").glob("*.py"))},
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
    }


def run_baseline(root: Path, config: dict, prepare_only: bool = False) -> list[dict]:
    """Preparar datos y entrenar la matriz configurada, sin sobrescribir corridas.

    El presupuesto exacto es bytes del train preparado × épocas; los idiomas
    pueden tener distintos bytes aunque compartan IDs de fragmentos paralelos.
    Se garantiza igualdad de texto entre tokenizadores de un mismo idioma.
    """
    if config["vocabulary_size"] < 256 or config["training"]["epochs"] < 1:
        raise ValueError("Se requieren al menos 256 piezas y una época")
    if not set(config["tokenizers"]) <= TOKENIZERS.keys():
        raise ValueError("Tokenizador no implementado")
    if not config["languages"] or not set(config["languages"]) <= {"en", "es"}:
        raise ValueError("Idiomas disponibles: en, es")
    corpus = config.get("corpus", "Books")
    data_root = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices")
    manifest = prepare_books(data_root, config["data"], corpus)
    print("Particiones:", {s: x["bytes"] for s, x in manifest["splits"].items()}, flush=True)
    if prepare_only:
        return []
    directory = data_root / config["data"]["name"]
    records = {split: [json.loads(line) for line in (directory / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
               for split in ("train", "validation")}
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    device = config["device"]
    provenance = _provenance(root)
    summaries = []
    for language in config["languages"]:
        documents = {split: [r["texts"][language] for r in rows] for split, rows in records.items()}
        signal = None
        signal_seconds = 0.0
        if "information" in config["tokenizers"]:
            started = time.perf_counter()
            signal = crossfit_information(documents["train"], [r["group"] for r in records["train"]], **config["information"]["ngram"])
            signal_seconds = time.perf_counter() - started
            print(f"Señal {language}: {signal_seconds:.1f} s; mitades {signal.metadata['fold_bytes']}", flush=True)
        for name in config["tokenizers"]:
            started = time.perf_counter()
            extra = {"signal": signal, "alpha": config["information"]["alpha"]} if name == "information" else {}
            tokenizer = TOKENIZERS[name].train(documents["train"], config["vocabulary_size"] - 256, **extra)
            tokenizer_seconds = time.perf_counter() - started
            if len(tokenizer.vocabulary) != config["vocabulary_size"]:
                raise ValueError("Corpus insuficiente para el vocabulario solicitado")
            streams = {split: encode_documents(tokenizer, texts) for split, texts in documents.items()}
            lengths = token_byte_lengths(tokenizer)
            information_metrics = None
            if signal is not None:
                information_metrics = {
                    "train_type_mean": token_information_metrics(tokenizer, documents["train"], type_means=signal.type_means),
                    "train_occurrence": token_information_metrics(tokenizer, documents["train"], occurrence_scores=signal.occurrence_scores),
                    "validation_occurrence": token_information_metrics(tokenizer, documents["validation"], model=signal.evaluation_model),
                    "p_audit": audit_type_approximation(tokenizer, documents["train"], signal),
                }
            for split, texts in documents.items():
                expected_bytes = manifest["splits"][split]["bytes"][language]
                if int(lengths[streams[split]].sum()) != expected_bytes:
                    raise AssertionError("No se conservaron todos los bytes")
                for text in texts:
                    if tokenizer.decode(tokenizer.encode(text)) != text:
                        raise AssertionError("El tokenizador no es reversible")
            for seed in config["training"]["seeds"]:
                run_dir = root / "outputs" / config["experiment"] / f"{name}_{language}_seed{seed}"
                # Fallar pronto si existe una corrida, incluso incompleta.
                run_dir.mkdir(parents=True, exist_ok=False)
                _write_json(run_dir / "config.json", config)
                _write_json(run_dir / "data_manifest.json", manifest)
                _write_json(run_dir / "tokenizer.json", {
                    "class": name, "pretokenization": "whitespace/non-whitespace UTF-8 blocks",
                    "vocabulary_hex": [piece.hex() for piece in tokenizer.vocabulary],
                    "steps": [asdict(step) for step in tokenizer.steps],
                    "information_steps": list(getattr(tokenizer, "information_steps", ())),
                })
                torch.manual_seed(seed)
                model_config = GPTConfig(vocab_size=len(lengths), **config["model"])
                model = GPT(model_config).to(device)
                initial_hash = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
                settings = {k: v for k, v in config["training"].items() if k not in {"epochs", "seeds"}}
                train_config = TrainConfig(
                    byte_budget=manifest["splits"]["train"]["bytes"][language] * config["training"]["epochs"],
                    seed=seed, sampling="sequential_epochs", **settings,
                )
                print(f"Entrenando {name}/{language}, semilla {seed}, {train_config.byte_budget:,} bytes", flush=True)
                history = train(model, streams["train"], streams["validation"], lengths, train_config, device)
                for row in history:
                    if not math.isfinite(row["train_loss"]):
                        row["train_loss"] = None
                if history[-1]["train_bytes"] != train_config.byte_budget:
                    raise AssertionError("La exposición difiere del presupuesto exacto")
                if history[-1]["val_bytes"] != manifest["splits"]["validation"]["bytes"][language]:
                    raise AssertionError("La evaluación omitió texto")
                summary = {
                    "status": "completed", "stage": "baseline exploratorio; sin test ni selección de hiperparámetros",
                    "language": language, "tokenizer": name, "seed": seed, "corpus": corpus,
                    "model": asdict(model_config), "parameters": sum(p.numel() for p in model.parameters()),
                    "initial_parameters_sha256": initial_hash, "training": asdict(train_config),
                    "data": manifest, "config": config, "provenance": provenance,
                    "device": device, "threads": config["threads"], "deterministic_algorithms": True,
                    "tokenizer_seconds": tokenizer_seconds,
                    "signal_seconds": signal_seconds, "signal": signal.metadata if signal is not None else None,
                    "information_metrics": information_metrics,
                    "tokens_per_byte": {s: int((stream != len(lengths) - 1).sum()) / manifest["splits"][s]["bytes"][language]
                                        for s, stream in streams.items()},
                    "flops_scope": "Estimación de entrenamiento; incluye posiciones BOS y padding; excluye evaluación y tokenizador",
                    "history": history,
                }
                torch.save({"config": asdict(model_config), "state_dict": model.state_dict()}, run_dir / "model.pt")
                _write_json(run_dir / "summary.json", summary)
                summaries.append(summary)
                print(f"{name}/{language}: BPB validación {history[0]['val_bpb']:.3f} → {history[-1]['val_bpb']:.3f}; {run_dir.relative_to(root)}", flush=True)
    return summaries
