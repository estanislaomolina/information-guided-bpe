"""Piloto 08: controles en desarrollo con inicialización por pieza.

No busca hiperparámetros ni abre confirmation. Reutiliza selección y datos
de v2, entrena de nuevo los modelos y cruza semillas léxicas/neurales del
control aleatorio. La configuración y los hashes se fijan antes de entrenar.
"""

import json
from pathlib import Path
import statistics
import time

from .bpe_random import BPERandom
from .corpora import sha256
from .experiment import _write_json
from .information import ByteNGram, token_information_metrics
from .iteration import _base, _train_variant, fingerprint, load_tokenizer, save_tokenizer
from .iteration_data import read_split


DEVELOPMENT_SPLITS = ("train", "signal_dev", "model_dev")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_protocol(root: Path, settings: dict) -> dict:
    """Fijar entradas históricas sin leer métricas ni textos de reserva.

    No se heredan las elecciones de nuevo: se reutiliza el ganador congelado.
    Cambiar configuración, código o entradas exige otro nombre de experimento.
    """
    if settings["experiment"] == settings["source_experiment"]:
        raise ValueError("Usar un experimento distinto del histórico")
    for key in ("model_seeds", "random_tokenizer_seeds"):
        values = settings[key]
        if not values or len(values) != len(set(values)) or any(type(v) is not int or v < 0 for v in values):
            raise ValueError("Las semillas deben ser enteros no negativos, distintos y no vacíos")
    source = root / "outputs" / settings["source_experiment"]
    previous = _read_json(source / "protocol.json")
    frozen = _read_json(source / "freeze.json")
    if (fingerprint(previous["config"]) != frozen["config_sha256"]
            or sha256(source / "protocol.json") != frozen["protocol_sha256"]):
        raise ValueError("La selección histórica no coincide con su protocolo")
    original = previous["config"]
    conditions, inputs = [], {}
    requested = [(c["corpus"], c["language"]) for c in settings["conditions"]]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Elegir condiciones distintas y no vacías")
    for corpus, language in requested:
        selected = next(c for c in frozen["conditions"] if c["corpus"] == corpus and c["language"] == language)
        base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / settings["source_experiment"]
        manifest = _read_json(base / "manifest.json")
        for split in DEVELOPMENT_SPLITS:
            expected = frozen["data_hashes"][corpus][split]
            if manifest["splits"][split]["sha256"] != expected or sha256(base / f"{split}.jsonl") != expected:
                raise ValueError("Cambió una partición de desarrollo histórica")
        names = ["bpe", "bpe_a", selected["winner"]["name"]]
        if original["random_seed"] in settings["random_tokenizer_seeds"]:
            names.append("random")
        token_dir = source / corpus / language / "tokenizers"
        inputs[f"{corpus}/{language}"] = {
            "manifest": sha256(base / "manifest.json"),
            "tokenizers": {name: sha256(token_dir / f"{name}.json") for name in names},
        }
        conditions.append({"corpus": corpus, "language": language, "winner": selected["winner"]})
    return {
        **settings, "initialization": "piece_v1", "vocabulary_size": original["vocabulary_size"],
        "model": original["model"], "training": original["training"], "ngram": original["ngram"],
        "tokens_per_byte_cap": original["tokens_per_byte_cap"], "conditions": conditions,
        "source_random_seed": original["random_seed"],
        "inputs": inputs, "source_freeze_sha256": sha256(source / "freeze.json"),
        "implementation": {p.name: sha256(p) for p in sorted((root / "src/information_guided_bpe").glob("*.py"))},
        "scope": "diagnóstico de desarrollo; sin búsqueda nueva ni consulta de reserva",
    }


def variants(config):
    """Tres reglas fijas más un tokenizador por semilla del control aleatorio."""
    return ["bpe", "bpe_a", "information"] + [f"random_s{s}" for s in config["random_tokenizer_seeds"]]


def _prepared(directory):
    report = _read_json(directory / "prepared.json")
    for name, digest in report["tokenizer_sha256"].items():
        if sha256(directory / "tokenizers" / f"{name}.json") != digest:
            raise ValueError("Cambió un tokenizador preparado")
    return report


def prepare_condition(root, config, condition):
    """Auditar fronteras, bytes y CV con una única señal entrenada en train.

    CV se mide por ocurrencia en model_dev para todas las variantes con el
    mismo n-grama. No es una nueva señal para elegir alpha ni un resultado
    independiente. El costo previo de crear tokenizadores reutilizados queda
    fuera del tiempo incremental de este piloto.
    """
    corpus, language = condition["corpus"], condition["language"]
    output = root / "outputs" / config["experiment"] / corpus / language
    output.mkdir(parents=True, exist_ok=True)
    if (output / "prepared.json").exists():
        return _prepared(output)
    base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["source_experiment"]
    manifest = _read_json(base / "manifest.json")
    documents = {s: [r["texts"][language] for r in read_split(base, manifest, s)] for s in DEVELOPMENT_SPLITS}
    source = root / "outputs" / config["source_experiment"] / corpus / language / "tokenizers"
    token_dir = output / "tokenizers"
    token_dir.mkdir(exist_ok=True)
    tokenizers, timings = {}, {}
    for name in variants(config):
        started = time.perf_counter()
        if name.startswith("random_s"):
            seed = int(name.removeprefix("random_s"))
            reused = seed == config["source_random_seed"]
            tokenizer = (load_tokenizer(source / "random.json") if reused else
                         BPERandom.train(documents["train"], config["vocabulary_size"] - 256,
                                         alpha=condition["winner"]["alpha"], seed=seed))
        else:
            reused = True
            historical = condition["winner"]["name"] if name == "information" else name
            tokenizer = load_tokenizer(source / f"{historical}.json")
        if len(tokenizer.vocabulary) != config["vocabulary_size"]:
            raise ValueError("Vocabulario de tamaño inesperado")
        timings[name] = {"reused": reused, "load_or_fit_seconds": time.perf_counter() - started}
        path = token_dir / f"{name}.json"
        metadata = {"rule": name, "source_experiment": config["source_experiment"],
                    "alpha": condition["winner"]["alpha"] if name.startswith("random_s") or name == "information" else None}
        if path.exists():
            old = load_tokenizer(path)
            if old.vocabulary != tokenizer.vocabulary or old.steps != tokenizer.steps:
                raise ValueError("No se sobrescribe un tokenizador distinto")
        else:
            save_tokenizer(path, tokenizer, metadata)
        tokenizers[name] = tokenizer
    started = time.perf_counter()
    signal = ByteNGram(order=condition["winner"]["order"], **{k: v for k, v in config["ngram"].items() if k != "seed"}).fit(documents["train"])
    signal_seconds = time.perf_counter() - started
    baseline = tokenizers["bpe"]
    baseline_pieces = {split: [[baseline.vocabulary[i] for i in baseline.encode(text)] for text in texts]
                       for split, texts in documents.items()}
    rows = []
    for name, tokenizer in tokenizers.items():
        splits = {}
        for split, texts in documents.items():
            changed = tokens = 0
            for text, reference in zip(texts, baseline_pieces[split]):
                ids = tokenizer.encode(text)
                pieces = [tokenizer.vocabulary[i] for i in ids]
                if b"".join(pieces) != text.encode("utf-8") or tokenizer.decode(ids) != text:
                    raise AssertionError("La codificación no conserva el texto")
                changed += pieces != reference
                tokens += len(ids)
            splits[split] = {"documents": len(texts), "different_piece_sequences": changed,
                             "tokens": tokens, "bytes": manifest["splits"][split]["bytes"][language],
                             "tokens_per_byte": tokens / manifest["splits"][split]["bytes"][language]}
        metrics = token_information_metrics(tokenizer, documents["model_dev"], model=signal)
        rows.append({"variant": name, "same_vocabulary_pieces_as_bpe": set(tokenizer.vocabulary) == set(baseline.vocabulary),
                     "splits": splits, "model_dev_information": metrics, **timings[name]})
    report = {"corpus": corpus, "language": language, "winner": condition["winner"], "rows": rows,
              "signal_fit_seconds": signal_seconds,
              "tokenizer_sha256": {n: sha256(token_dir / f"{n}.json") for n in tokenizers}}
    _write_json(output / "prepared.json", report)
    return report


def run_replication(root: Path, settings: dict, *, stage="prepare", corpus=None, language=None):
    """Preparar o entrenar condiciones del protocolo; jamás abrir la reserva.

    Reanuda corridas completas verificadas. Los intentos incompletos se vuelven
    a entrenar; started.json registra cada intento y su costo puede no estar
    cuantificado si el proceso se interrumpe antes de persistir el historial.
    """
    if stage not in {"prepare", "train"}:
        raise ValueError("Etapas disponibles: prepare, train")
    config = resolve_protocol(root, settings)
    conditions = [c for c in config["conditions"] if (corpus is None or c["corpus"] == corpus)
                  and (language is None or c["language"] == language)]
    if not conditions:
        raise ValueError("El filtro no contiene condiciones del protocolo")
    _base(root, config)
    for condition in conditions:
        prepare_condition(root, config, condition)
        if stage == "prepare":
            continue
        c, lang = condition["corpus"], condition["language"]
        base = root / "data" / ("opus_books" if c == "Books" else "opus_globalvoices") / config["source_experiment"]
        manifest = _read_json(base / "manifest.json")
        for name in variants(config):
            for seed in config["model_seeds"]:
                out = root / "outputs" / config["experiment"] / c / lang / "models" / f"{name}_seed{seed}"
                attempt = out / "started.json"
                if attempt.exists() and not (out / "summary.json").exists():
                    previous = out / "previous_attempts"
                    previous.mkdir(exist_ok=True)
                    archived = previous / f"attempt_{len(list(previous.glob('*.json'))):03d}.json"
                    archived.write_bytes(attempt.read_bytes())
                _train_variant(root, config, c, lang, name, seed, base, manifest,
                               root / "outputs" / config["experiment"] / c / lang / "tokenizers" / f"{name}.json")
    return collect_replication(root, settings)


def collect_replication(root: Path, settings: dict, *, allow_code_changes=False):
    """Leer métricas disponibles y diferencias pareadas sin pseudorreplicación.

    Cada tokenizador aleatorio conserva su fila con media/desvío entre semillas
    de modelo. No se presentan sus nueve modelos como nueve réplicas léxicas.
    Los desvíos son descriptivos, no intervalos de confianza confirmatorios.
    La lectura histórica puede admitir explícitamente código de análisis nuevo,
    conservando el protocolo registrado y verificando datos/checkpoints. Esa
    opción no habilita entrenamiento ni modifica las firmas históricas.
    """
    base = root / "outputs" / settings["experiment"]
    expected = len(settings["conditions"]) * (3 + len(settings["random_tokenizer_seeds"])) * len(settings["model_seeds"])
    if not (base / "protocol.json").exists():
        return {"status": "pendiente", "completed": 0, "expected": expected, "rows": [], "paired": [], "descriptive": [], "prepared": []}
    current = resolve_protocol(root, settings)
    protocol = _read_json(base / "protocol.json")
    config = protocol["config"]
    if protocol["config_sha256"] != fingerprint(config):
        raise ValueError("Cambió el protocolo registrado")
    code_changes = sorted(name for name in set(current["implementation"]) | set(config["implementation"])
                          if current["implementation"].get(name) != config["implementation"].get(name))
    if ({k: v for k, v in config.items() if k != "implementation"}
            != {k: v for k, v in current.items() if k != "implementation"}
            or (code_changes and not allow_code_changes)):
        raise ValueError("Cambió el protocolo o sus entradas")
    rows, prepared, pending, incomplete = [], [], [], []
    for condition in config["conditions"]:
        corpus, language = condition["corpus"], condition["language"]
        directory = base / corpus / language
        if (directory / "prepared.json").exists():
            prepared.append(_prepared(directory))
        for name in variants(config):
            for seed in config["model_seeds"]:
                run = directory / "models" / f"{name}_seed{seed}"
                path = run / "summary.json"
                if not path.exists():
                    pending.append(f"{corpus}/{language}/{name}/seed{seed}")
                    if (run / "started.json").exists():
                        incomplete.append(str(run.relative_to(root)))
                    continue
                summary = _read_json(path)
                signature = summary["signature"]
                if (signature["config_sha256"] != fingerprint(config)
                        or signature["tokenizer_sha256"] != sha256(directory / "tokenizers" / f"{name}.json")
                        or summary["checkpoint_sha256"] != sha256(run / "model.pt")):
                    raise ValueError("Una corrida completa no coincide con sus artefactos")
                final = summary["history"][-1]
                rows.append({"corpus": corpus, "language": language, "variant": name, "model_seed": seed,
                             "tokenizer_seed": int(name.removeprefix("random_s")) if name.startswith("random_s") else None,
                             "bpb": final["val_bpb"], "loss_cv": final["val_loss_cv"],
                             "train_bytes": final["train_bytes"], "train_flops": final["train_flops"], "seconds": final["seconds"]})
                incomplete.extend(str(p.relative_to(root)) for p in (run / "previous_attempts").glob("*.json"))
    paired, descriptive = [], []
    for row in rows:
        baseline = next((r for r in rows if r["corpus"] == row["corpus"] and r["language"] == row["language"]
                         and r["model_seed"] == row["model_seed"] and r["variant"] == "bpe"), None)
        if baseline is not None:
            if baseline["train_bytes"] != row["train_bytes"]:
                raise AssertionError("Exposición desigual")
            paired.append({**row, "bpb_change_percent": 100 * (row["bpb"] / baseline["bpb"] - 1),
                           "flops_ratio": row["train_flops"] / baseline["train_flops"]})
    for condition in config["conditions"]:
        for name in variants(config):
            group = [r for r in paired if r["corpus"] == condition["corpus"] and r["language"] == condition["language"] and r["variant"] == name]
            if group:
                values = [r["bpb_change_percent"] for r in group]
                descriptive.append({"corpus": condition["corpus"], "language": condition["language"], "variant": name,
                                    "model_replicates": len(group), "expected_model_replicates": len(config["model_seeds"]),
                                    "mean_bpb_change_percent": statistics.mean(values),
                                    "sd_bpb_change_percent": statistics.stdev(values) if len(values) > 1 else None,
                                    "wins_against_bpe": sum(v < 0 for v in values)})
    return {"status": "completo" if len(rows) == expected else "parcial", "completed": len(rows), "expected": expected,
            "code_changes_since_training": code_changes,
            "rows": rows, "paired": paired, "descriptive": descriptive, "prepared": prepared, "pending": pending,
            "incomplete_attempts": incomplete,
            "total_completed_train_bytes": sum(r["train_bytes"] for r in rows),
            "total_completed_train_flops": sum(r["train_flops"] for r in rows),
            "total_completed_seconds": sum(r["seconds"] for r in rows)}
