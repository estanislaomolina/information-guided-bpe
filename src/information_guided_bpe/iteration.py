"""Iteración de desarrollo con selección explícita y reserva bloqueada.

Las métricas de confirmation solo se leen después de persistir freeze.json
para todas las condiciones. Ningún ranking consulta esa partición. La reserva
se usa una vez para BPE/información y no convierte este piloto en el survey.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from .bpe import BPE, MergeStep
from .bpe_a import BPEA
from .bpe_information import BPEInformation
from .bpe_random import BPERandom
from .corpora import sha256
from .experiment import _provenance, _write_json
from .information import ByteNGram, crossfit_information, token_information_metrics
from .iteration_data import prepare_iteration, read_split
from .lm import GPT, GPTConfig, TrainConfig, encode_documents, evaluate, piece_initialized_gpt, token_byte_lengths, train


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _base(root, config):
    directory = root / "outputs" / config["experiment"]
    directory.mkdir(parents=True, exist_ok=True)
    policy = directory / "protocol.json"
    if policy.exists():
        if json.loads(policy.read_text())["config"] != config:
            raise ValueError("El protocolo está fijado: usar otro experiment para cambiarlo")
    else:
        _write_json(policy, {"config": config, "config_sha256": fingerprint(config), "provenance": _provenance(root)})
    return directory


def _data(root, config, corpus):
    base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["experiment"]
    return base, json.loads((base / "manifest.json").read_text())


def _texts(records, language):
    return [record["texts"][language] for record in records]


def save_tokenizer(path, tokenizer, metadata):
    _write_json(path, {"metadata": metadata, "vocabulary_hex": [piece.hex() for piece in tokenizer.vocabulary],
                       "steps": [asdict(step) for step in tokenizer.steps],
                       "information_steps": list(getattr(tokenizer, "information_steps", ()))})


def load_tokenizer(path):
    """La codificación no necesita volver a estimar la señal de entrenamiento."""
    saved = json.loads(path.read_text())
    return BPE(tuple(bytes.fromhex(piece) for piece in saved["vocabulary_hex"]),
               tuple(MergeStep(pair=tuple(step["pair"]), **{k: v for k, v in step.items() if k != "pair"}) for step in saved["steps"]))


def shortlist_candidates(candidates, count, cap):
    """Filtrar por longitud y ordenar por CV; jamás usar una métrica de reserva."""
    admissible = [c for c in candidates if c["tokens_per_byte_ratio"] <= cap]
    if not admissible:
        raise ValueError("Ningún candidato cumple el margen de tokens/byte en desarrollo")
    return sorted(admissible, key=lambda c: (c["information_cv"], c["tokens_per_byte_ratio"], -c["alpha"]))[:count]


def _train_variant(root, config, corpus, language, name, seed, directory, manifest, tokenizer_path):
    """Entrenar solo con train y monitorizar exclusivamente model_dev.

    Reanudar utiliza únicamente corridas completas con la misma configuración,
    datos y tokenizador; una corrida incompleta se repite sin inventar métricas.
    """
    out = root / "outputs" / config["experiment"] / corpus / language / "models" / f"{name}_seed{seed}"
    signature = {"config_sha256": fingerprint(config), "tokenizer_sha256": sha256(tokenizer_path),
                 "train_sha256": manifest["splits"]["train"]["sha256"],
                 "model_dev_sha256": manifest["splits"]["model_dev"]["sha256"], "seed": seed}
    summary_path = out / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary["signature"] != signature or sha256(out / "model.pt") != summary["checkpoint_sha256"]:
            raise ValueError("Cambió una corrida completa; no se sobrescribe")
        return summary
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(tokenizer_path)
    train_documents = _texts(read_split(directory, manifest, "train"), language)
    dev_documents = _texts(read_split(directory, manifest, "model_dev"), language)
    streams = [encode_documents(tokenizer, docs) for docs in (train_documents, dev_documents)]
    lengths = token_byte_lengths(tokenizer)
    if len(tokenizer.vocabulary) != config["vocabulary_size"]:
        raise ValueError("El vocabulario aprendido no tiene el tamaño solicitado")
    for docs, stream in zip((train_documents, dev_documents), streams):
        if sum(len(t.encode("utf-8")) for t in docs) != int(lengths[stream].sum()):
            raise AssertionError("La codificación no conservó bytes")
        if any(tokenizer.decode(tokenizer.encode(t)) != t for t in docs):
            raise AssertionError("La codificación no es reversible")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model_config = GPTConfig(vocab_size=len(lengths), **config["model"])
    initialization = config.get("initialization", "legacy_id")
    if initialization == "piece_v1":
        model = piece_initialized_gpt(model_config, tokenizer.vocabulary, seed)
    elif initialization == "legacy_id":
        model = GPT(model_config)
    else:
        raise ValueError("Inicialización desconocida")
    model = model.to(config["device"])
    initial = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    settings = {k: v for k, v in config["training"].items() if k != "epochs"}
    train_config = TrainConfig(byte_budget=manifest["splits"]["train"]["bytes"][language] * config["training"]["epochs"],
                               sampling="sequential_epochs", seed=seed, **settings)
    _write_json(out / "started.json", {"signature": signature, "training": asdict(train_config), "provenance": _provenance(root)})
    print(f"Entrenando {corpus}/{language}/{name}/seed{seed}: {train_config.byte_budget:,} bytes", flush=True)
    history = train(model, streams[0], streams[1], lengths, train_config, config["device"])
    for row in history:
        if not math.isfinite(row["train_loss"]):
            row["train_loss"] = None
    if history[-1]["train_bytes"] != train_config.byte_budget or history[-1]["val_bytes"] != manifest["splits"]["model_dev"]["bytes"][language]:
        raise AssertionError("Exposición/cobertura incorrecta")
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict()}, out / "model.pt")
    summary = {"corpus": corpus, "language": language, "variant": name, "seed": seed, "signature": signature,
               "model": asdict(model.config), "initial_parameters_sha256": initial,
               "training": asdict(train_config), "parameters": sum(p.numel() for p in model.parameters()),
               "history": history, "checkpoint_sha256": sha256(out / "model.pt"), "provenance": _provenance(root)}
    _write_json(summary_path, summary)
    print(f"Completado {corpus}/{language}/{name}/seed{seed}: dev BPB {history[-1]['val_bpb']:.5f}; {history[-1]['seconds']:.1f} s", flush=True)
    return summary


def development_condition(arguments):
    root_text, config, corpus, language = arguments
    root = Path(root_text)
    output = root / "outputs" / config["experiment"] / corpus / language
    output.mkdir(parents=True, exist_ok=True)
    directory, manifest = _data(root, config, corpus)
    report_path = output / "development.json"
    if report_path.exists():
        return json.loads(report_path.read_text())
    if (root / "outputs" / config["experiment"] / "freeze.json").exists():
        raise ValueError("No se puede reabrir selección después de congelarla")
    train_records = read_split(directory, manifest, "train")
    docs = _texts(train_records, language)
    signal_docs = _texts(read_split(directory, manifest, "signal_dev"), language)
    order_report_path = output / "orders.json"
    if order_report_path.exists():
        orders = json.loads(order_report_path.read_text())
    else:
        orders = []
        for order in config["orders"]:
            started = time.perf_counter()
            settings = {k: v for k, v in config["ngram"].items() if k != "seed"}
            model = ByteNGram(order=order, **settings).fit(docs)
            bits = sum(math.fsum(model.surprise(text)) for text in signal_docs)
            total_bytes = sum(len(text.encode("utf-8")) for text in signal_docs)
            orders.append({"order": order, "signal_dev_bpb": bits / total_bytes, "bytes": total_bytes,
                           "seconds": time.perf_counter() - started})
            print(f"Señal {corpus}/{language}/orden{order}: BPB {bits / total_bytes:.5f}", flush=True)
            del model
            gc.collect()
        _write_json(order_report_path, orders)
    selected_order = min(orders, key=lambda row: (row["signal_dev_bpb"], row["order"]))["order"]
    signal = crossfit_information(docs, [r["group"] for r in train_records], order=selected_order, **config["ngram"])
    token_dir = output / "tokenizers"
    token_dir.mkdir(exist_ok=True)
    merges = config["vocabulary_size"] - 256
    baseline_path = token_dir / "bpe.json"
    if baseline_path.exists():
        baseline = load_tokenizer(baseline_path)
    else:
        baseline = BPE.train(docs, merges)
        save_tokenizer(baseline_path, baseline, {"rule": "bpe"})
    baseline_metrics = token_information_metrics(baseline, signal_docs, model=signal.evaluation_model)
    candidates = []
    for alpha in config["alphas"]:
        name = f"information_a{alpha:.1f}"
        path = token_dir / f"{name}.json"
        started = time.perf_counter()
        if path.exists():
            tokenizer = load_tokenizer(path)
        else:
            tokenizer = BPEInformation.train(docs, merges, alpha=alpha, signal=signal)
            save_tokenizer(path, tokenizer, {"rule": "information", "alpha": alpha, "order": selected_order, "signal": signal.metadata})
        metrics = token_information_metrics(tokenizer, signal_docs, model=signal.evaluation_model)
        candidate = {"name": name, "alpha": alpha, "order": selected_order, "information_cv": metrics["cv"],
                     "information_cv_ratio": metrics["cv"] / baseline_metrics["cv"],
                     "tokens_per_byte_ratio": metrics["tokens"] / baseline_metrics["tokens"],
                     "seconds_this_call": time.perf_counter() - started}
        candidates.append(candidate)
        print(f"Tokenizador {corpus}/{language}/{name}: CV {metrics['cv']:.5f}; razón tokens {candidate['tokens_per_byte_ratio']:.5f}", flush=True)
    _write_json(output / "tokenizer_screen.json", {"order": selected_order, "signal": signal.metadata,
                 "baseline_metrics": baseline_metrics, "candidates": candidates})
    shortlist = shortlist_candidates(candidates, config["shortlist_size"], config["tokens_per_byte_cap"])
    # La señal puede ser grande; las métricas de la reserva se estiman después
    # con el modelo elegido, sin conservar tres órdenes simultáneamente.
    del signal
    gc.collect()
    seed = config["selection_seed"]
    trained = {"bpe": _train_variant(root, config, corpus, language, "bpe", seed, directory, manifest, baseline_path)}
    for candidate in shortlist:
        name = candidate["name"]
        trained[name] = _train_variant(root, config, corpus, language, name, seed, directory, manifest, token_dir / f"{name}.json")
    winner = min(shortlist, key=lambda candidate: (trained[candidate["name"]]["history"][-1]["val_bpb"], -candidate["alpha"]))
    # Controles no intervienen en el ranking de alphas. La regla aleatoria
    # comparte el alpha ganador y tiene semilla del tokenizador independiente.
    for name, cls, kwargs in (("bpe_a", BPEA, {}), ("random", BPERandom, {"alpha": winner["alpha"], "seed": config["random_seed"]})):
        path = token_dir / f"{name}.json"
        if not path.exists():
            tokenizer = cls.train(docs, merges, **kwargs)
            save_tokenizer(path, tokenizer, {"rule": name, **kwargs})
        trained[name] = _train_variant(root, config, corpus, language, name, seed, directory, manifest, path)
    result = {"corpus": corpus, "language": language, "order": selected_order, "orders": orders,
              "candidates": candidates, "shortlist": [c["name"] for c in shortlist], "winner": winner,
              "selection_metric": "BPB final en model_dev, semilla 0",
              "development_bpb": {name: row["history"][-1]["val_bpb"] for name, row in trained.items()},
              "data_hashes": {s: row["sha256"] for s, row in manifest["splits"].items()}}
    _write_json(report_path, result)
    return result


def confirmation_condition(arguments):
    root_text, config, corpus, language = arguments
    root = Path(root_text)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output = root / "outputs" / config["experiment"] / corpus / language
    path = output / "confirmation.json"
    if path.exists():
        return json.loads(path.read_text())
    frozen_path = root / "outputs" / config["experiment"] / "freeze.json"
    frozen = json.loads(frozen_path.read_text())
    if frozen["config_sha256"] != fingerprint(config):
        raise ValueError("Cambió el protocolo congelado")
    selected = next(c for c in frozen["conditions"] if c["corpus"] == corpus and c["language"] == language)
    winner = selected["winner"]["name"]
    directory, manifest = _data(root, config, corpus)
    summaries = []
    # Completar todas las semillas antes de leer la reserva de esta condición.
    for name in ("bpe", winner):
        for seed in config["confirmation_seeds"]:
            summaries.append(_train_variant(root, config, corpus, language, name, seed, directory, manifest,
                                            output / "tokenizers" / f"{name}.json"))
    token_hashes = {name: sha256(output / "tokenizers" / f"{name}.json") for name in ("bpe", winner)}
    reservation = _texts(read_split(directory, manifest, "confirmation", frozen_selection=frozen_path), language)
    before = output / "confirmation_opened.json"
    if before.exists():
        raise ValueError("La reserva ya fue abierta pero falta el resultado: revisar sin repetir selección")
    _write_json(before, {"freeze_sha256": sha256(frozen_path), "tokenizer_sha256": token_hashes,
                         "checkpoint_sha256": [s["checkpoint_sha256"] for s in summaries]})
    rows = []
    for summary in summaries:
        name, seed = summary["variant"], summary["seed"]
        tokenizer = load_tokenizer(output / "tokenizers" / f"{name}.json")
        model_path = output / "models" / f"{name}_seed{seed}" / "model.pt"
        saved = torch.load(model_path, map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**saved["config"])).to(config["device"])
        model.load_state_dict(saved["state_dict"])
        metrics = evaluate(model, encode_documents(tokenizer, reservation), token_byte_lengths(tokenizer),
                           config["training"]["batch_size"], config["device"])
        if metrics["bytes"] != manifest["splits"]["confirmation"]["bytes"][language]:
            raise AssertionError("La evaluación de reserva omitió bytes")
        rows.append({"variant": name, "seed": seed, **metrics,
                     "train_bytes": summary["history"][-1]["train_bytes"],
                     "train_flops": summary["history"][-1]["train_flops"],
                     "initial_parameters_sha256": summary["initial_parameters_sha256"]})
    pairs = []
    for seed in config["confirmation_seeds"]:
        bpe = next(row for row in rows if row["variant"] == "bpe" and row["seed"] == seed)
        info = next(row for row in rows if row["variant"] == winner and row["seed"] == seed)
        if bpe["initial_parameters_sha256"] != info["initial_parameters_sha256"] or bpe["train_bytes"] != info["train_bytes"]:
            raise AssertionError("Las reglas no comparten inicialización/exposición")
        pairs.append({"seed": seed, "bpb_ratio": info["bpb"] / bpe["bpb"],
                      "bpe_bpb": bpe["bpb"], "information_bpb": info["bpb"],
                      "tokens_per_byte_ratio": info["tokens"] / bpe["tokens"],
                      "flops_ratio": info["train_flops"] / bpe["train_flops"]})
    result = {"corpus": corpus, "language": language, "winner": selected["winner"], "rows": rows, "pairs": pairs,
              "freeze_sha256": sha256(frozen_path), "reservation_groups": manifest["splits"]["confirmation"]["groups"],
              "status": "evaluación única completada; no usar para ajustar parámetros"}
    _write_json(path, result)
    print(f"Reserva {corpus}/{language}: cambio BPB medio {100 * (sum(p['bpb_ratio'] for p in pairs) / len(pairs) - 1):+.3f}%", flush=True)
    return result


def run_iteration(root: Path, config: dict, stage="all", workers=2):
    """Fases reanudables; una reserva ya abierta no habilita nueva selección."""
    output = _base(root, config)
    for corpus in config["corpora"]:
        directory, manifest = prepare_iteration(root, config, corpus)
        print(corpus, {s: row["bytes"] for s, row in manifest["splits"].items()}, flush=True)
    if stage == "prepare":
        return
    jobs = [(str(root), config, corpus, language) for corpus in config["corpora"] for language in config["languages"]]
    freeze = output / "freeze.json"
    if not freeze.exists():
        with ProcessPoolExecutor(max_workers=workers) as pool:
            conditions = list(pool.map(development_condition, jobs))
        data_hashes = {}
        for corpus in config["corpora"]:
            _, manifest = _data(root, config, corpus)
            data_hashes[corpus] = {s: row["sha256"] for s, row in manifest["splits"].items()}
        _write_json(freeze, {"config_sha256": fingerprint(config), "protocol_sha256": sha256(output / "protocol.json"),
                             "conditions": conditions, "data_hashes": data_hashes})
        print("Selección congelada para todas las condiciones; la reserva sigue sin consultar.", flush=True)
    if stage == "development":
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(confirmation_condition, jobs))
    _write_json(output / "results.json", {"config": config, "confirmation": results})
