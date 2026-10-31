"""Piloto acotado de cohesión: cuatro condiciones, doce modelos previstos.

Reutiliza los 72 controles verificados de replication_v3 sin reentrenarlos.
El criterio CV de la propuesta se conserva como referencia explícita. Cada
elección nueva se registra como ablación exploratoria y no como selección
confirmatoria, cambio de la propuesta vigente ni búsqueda de hiperparámetros.
"""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch

from .bpe_cohesion import BPECohesion, crossfit_cohesion
from .corpora import sha256
from .experiment import _write_json
from .information import token_information_metrics
from .iteration import _base, _train_variant, fingerprint, load_tokenizer
from .iteration_data import read_split
from .replication import collect_replication


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_cohesion_protocol(root, settings):
    """Verificar comparabilidad y fijar entradas antes de cualquier corrida."""
    if settings["experiment"] == settings["control_experiment"]:
        raise ValueError("Usar una salida nueva para cohesión")
    root = Path(root)
    controls_settings = _json(root / "configs/replication_v3.json")
    if controls_settings["experiment"] != settings["control_experiment"]:
        raise ValueError("No coincide el experimento de controles")
    controls = collect_replication(root, controls_settings, allow_code_changes=True)
    if controls["status"] != "completo":
        raise ValueError("Se requieren los 72 controles completos y verificados")
    source_base = root / "outputs" / settings["control_experiment"]
    source = _json(source_base / "protocol.json")["config"]
    # No basta con compartir hiperparámetros: tampoco puede haber cambiado
    # el algoritmo del modelo, entrenamiento, inicialización o codificación.
    for name in ("lm.py", "iteration.py", "bpe.py"):
        if sha256(root / "src/information_guided_bpe" / name) != source["implementation"][name]:
            raise ValueError(f"Cambió {name}: no se pueden reutilizar esos controles")
    if (any(type(seed) is not int for seed in settings["model_seeds"])
            or settings["model_seeds"] != source["model_seeds"] or source["initialization"] != "piece_v1"):
        raise ValueError("Conservar las semillas y la inicialización por pieza de los controles")
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__}
    for path in source_base.glob("*/*/models/*/summary.json"):
        previous_runtime = _json(path)["provenance"]
        if any(previous_runtime[key] != value for key, value in runtime.items()):
            raise ValueError("Cambió el entorno Python/PyTorch/NumPy: revisar la reutilización de controles")
    requested = [(c["corpus"], c["language"]) for c in settings["conditions"]]
    available = [(c["corpus"], c["language"]) for c in source["conditions"]]
    if len(set(requested)) != len(requested) or set(requested) != set(available):
        raise ValueError("Conservar las cuatro condiciones; no elegir solo casos favorables")
    conditions = [next(c for c in source["conditions"] if (c["corpus"], c["language"]) == key) for key in requested]
    config = {
        **settings, "conditions": conditions, "source_experiment": source["source_experiment"],
        "model": source["model"], "training": source["training"], "initialization": source["initialization"],
        "vocabulary_size": source["vocabulary_size"], "ngram": source["ngram"], "runtime": runtime,
        "tokens_per_byte_cap": source["tokens_per_byte_cap"], "device": source["device"], "threads": source["threads"],
        "criterion": "media cruzada por ocurrencia de [I(b|vacío)-I(b|a)]/bytes(b); maximizar; empate por ahorro y luego IDs",
        "source_inputs": source["inputs"],
        "control_protocol_sha256": sha256(source_base / "protocol.json"),
        "control_summaries_sha256": {str(p.relative_to(source_base)): sha256(p) for p in sorted(source_base.glob("*/*/models/*/summary.json"))},
        "control_prepared_sha256": {str(p.relative_to(source_base)): sha256(p) for p in sorted(source_base.glob("*/*/prepared.json"))},
        "implementation": {p.name: sha256(p) for p in sorted((root / "src/information_guided_bpe").glob("*.py"))},
        "scope": "ablación exploratoria del piloto; sin selección nueva de alpha/orden ni lectura de reserva",
    }
    return config, controls


def _data(root, config, corpus):
    base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["source_experiment"]
    return base, _json(base / "manifest.json")


def _prepared(output, config):
    report = _json(output / "prepared.json")
    if report["config_sha256"] != fingerprint(config) or report["tokenizer_sha256"] != sha256(output / "tokenizers/cohesion.json"):
        raise ValueError("Cambió una preparación completa; usar otro experimento")
    return report


def prepare_cohesion_condition(root, config, condition):
    """Ajustar solo con train y comprobar longitud antes del modelo neuronal.

    signal_dev aplica el margen heredado de 1,03. model_dev informa fronteras
    y CV para diagnóstico, pero no selecciona definición, alpha ni orden. Un
    fallo de longitud bloquea el entrenamiento: no dispara ajustes automáticos.
    """
    corpus, language = condition["corpus"], condition["language"]
    output = root / "outputs" / config["experiment"] / corpus / language
    output.mkdir(parents=True, exist_ok=True)
    if (output / "prepared.json").exists():
        return _prepared(output, config)
    started = time.perf_counter()
    base, manifest = _data(root, config, corpus)
    records = {split: read_split(base, manifest, split) for split in ("train", "signal_dev", "model_dev")}
    documents = {split: [r["texts"][language] for r in rows] for split, rows in records.items()}
    signal_started = time.perf_counter()
    signal = crossfit_cohesion(documents["train"], [r["group"] for r in records["train"]],
                              order=condition["winner"]["order"], **config["ngram"])
    signal_seconds = time.perf_counter() - signal_started
    token_started = time.perf_counter()
    tokenizer = BPECohesion.train(documents["train"], config["vocabulary_size"] - 256,
                                  signal=signal, alpha=condition["winner"]["alpha"])
    tokenizer_seconds = time.perf_counter() - token_started
    if len(tokenizer.vocabulary) != config["vocabulary_size"]:
        raise ValueError("No se aprendió el vocabulario previsto")
    if len(set(tokenizer.vocabulary)) != len(tokenizer.vocabulary):
        raise ValueError("Hay piezas duplicadas: no son compatibles con la inicialización por pieza")
    token_dir = output / "tokenizers"
    token_dir.mkdir(exist_ok=True)
    token_path = token_dir / "cohesion.json"
    payload = {"metadata": {"criterion": config["criterion"], "alpha": tokenizer.alpha, "signal": signal.metadata},
               "vocabulary_hex": [p.hex() for p in tokenizer.vocabulary],
               "steps": [asdict(step) for step in tokenizer.steps], "cohesion_steps": list(tokenizer.cohesion_steps)}
    # Normalizar tuplas como JSON para que reanudar una preparación incompleta
    # no confunda listas serializadas con una decisión distinta.
    payload = json.loads(json.dumps(payload))
    if token_path.exists() and _json(token_path) != payload:
        raise ValueError("No se sobrescribe un tokenizador distinto")
    if not token_path.exists():
        _write_json(token_path, payload)
    bpe = load_tokenizer(root / "outputs" / config["control_experiment"] / corpus / language / "tokenizers/bpe.json")
    splits = {}
    for split, texts in documents.items():
        changed = count = baseline_count = total_bytes = 0
        for text in texts:
            ids, reference_ids = tokenizer.encode(text), bpe.encode(text)
            pieces = [tokenizer.vocabulary[i] for i in ids]
            if tokenizer.decode(ids) != text or b"".join(pieces) != text.encode("utf-8"):
                raise AssertionError("La codificación no conserva el texto")
            changed += pieces != [bpe.vocabulary[i] for i in reference_ids]
            count += len(ids)
            baseline_count += len(reference_ids)
            total_bytes += sum(map(len, pieces))
        if total_bytes != manifest["splits"][split]["bytes"][language]:
            raise AssertionError("La codificación no conserva los bytes del manifiesto")
        splits[split] = {"documents": len(texts), "different_piece_sequences": changed, "tokens": count,
                         "bytes": total_bytes, "tokens_per_byte": count / total_bytes,
                         "tokens_per_byte_ratio_vs_bpe": count / baseline_count}
    final_metrics = {name: token_information_metrics(t, documents["model_dev"], model=signal.evaluation_model)
                     for name, t in (("bpe", bpe), ("cohesion", tokenizer))}
    report = {
        "config_sha256": fingerprint(config), "corpus": corpus, "language": language,
        "alpha": tokenizer.alpha, "order": condition["winner"]["order"],
        "tokenizer_sha256": sha256(token_path), "splits": splits,
        "passes_token_cap": splits["signal_dev"]["tokens_per_byte_ratio_vs_bpe"] <= config["tokens_per_byte_cap"],
        "same_vocabulary_pieces_as_bpe": set(tokenizer.vocabulary) == set(bpe.vocabulary),
        "model_dev_information": final_metrics, "signal": signal.metadata,
        "signal_seconds": signal_seconds, "tokenizer_seconds": tokenizer_seconds,
        "single_admissible_steps": sum(r["admissible"] == 1 for r in tokenizer.cohesion_steps),
        "steps_sacrificing_savings": sum(r["saved"] < r["a_max"] for r in tokenizer.cohesion_steps),
        "seconds": time.perf_counter() - started,
    }
    _write_json(output / "prepared.json", report)
    print(f"Preparado {corpus}/{language}: razón tokens/byte en signal_dev "
          f"{splits['signal_dev']['tokens_per_byte_ratio_vs_bpe']:.5f}; margen: {report['passes_token_cap']}", flush=True)
    return report


def require_token_cap(reports):
    """Ningún modelo empieza si falla una condición solicitada."""
    if not reports or any(not report["passes_token_cap"] for report in reports):
        raise ValueError("La preparación no cumple el margen: detener y analizar; no ajustar automáticamente")


def run_cohesion(root: Path, settings: dict, *, stage="prepare", corpus=None, language=None):
    """Preparar o entrenar con controles existentes y reserva cerrada.

    Una corrida completa se reutiliza solo con firmas coincidentes. Los
    intentos incompletos se archivan antes de repetir; su costo puede no haber
    quedado registrado. No se copian ni se presentan como nuevos los controles.
    """
    if stage not in {"prepare", "train"}:
        raise ValueError("Etapas disponibles: prepare, train")
    root = Path(root)
    config, _ = resolve_cohesion_protocol(root, settings)
    conditions = [c for c in config["conditions"] if (corpus is None or c["corpus"] == corpus)
                  and (language is None or c["language"] == language)]
    if not conditions:
        raise ValueError("No hay condiciones bajo ese filtro")
    _base(root, config)
    prepared = [prepare_cohesion_condition(root, config, c) for c in conditions]
    if stage == "train":
        require_token_cap(prepared)
        for condition in conditions:
            c, lang = condition["corpus"], condition["language"]
            base, manifest = _data(root, config, c)
            output = root / "outputs" / config["experiment"] / c / lang
            for seed in config["model_seeds"]:
                run = output / "models" / f"cohesion_seed{seed}"
                if (run / "started.json").exists() and not (run / "summary.json").exists():
                    archive = run / "previous_attempts"
                    archive.mkdir(exist_ok=True)
                    (archive / f"attempt_{len(list(archive.glob('*.json'))):03d}.json").write_bytes((run / "started.json").read_bytes())
                _train_variant(root, config, c, lang, "cohesion", seed, base, manifest, output / "tokenizers/cohesion.json")
    return collect_cohesion(root, settings)


def collect_cohesion(root: Path, settings: dict, *, allow_code_changes=False):
    """Leer métricas disponibles, con comparaciones pareadas por semilla.

    La admisión explícita de cambios de código solo afecta la lectura histórica;
    no modifica firmas ni permite entrenar con otro código. Cada tokenizador
    aleatorio conserva sus tres semillas de modelo y su identidad separada.
    """
    root = Path(root)
    output = root / "outputs" / settings["experiment"]
    expected = len(settings["conditions"]) * len(settings["model_seeds"])
    if not (output / "protocol.json").exists():
        return {"status": "pendiente", "completed": 0, "expected": expected, "prepared": [], "rows": [],
                "comparisons": [], "descriptive": [], "pending": [], "code_changes_since_training": []}
    current, controls = resolve_cohesion_protocol(root, settings)
    protocol = _json(output / "protocol.json")
    config = protocol["config"]
    changes = sorted(name for name in current["implementation"].keys() | config["implementation"].keys()
                     if current["implementation"].get(name) != config["implementation"].get(name))
    if (protocol["config_sha256"] != fingerprint(config)
            or {k: v for k, v in current.items() if k != "implementation"} != {k: v for k, v in config.items() if k != "implementation"}
            or (changes and not allow_code_changes)):
        raise ValueError("Cambió el protocolo de cohesión o sus entradas")
    rows, prepared, pending, comparisons, attempts = [], [], [], [], []
    for c in config["conditions"]:
        corpus, language = c["corpus"], c["language"]
        directory = output / corpus / language
        if (directory / "prepared.json").exists():
            # La preparación se firmó con el código registrado, no el lector actual.
            prepared.append(_prepared(directory, config))
        base, manifest = _data(root, config, corpus)
        for seed in config["model_seeds"]:
            run = directory / "models" / f"cohesion_seed{seed}"
            path = run / "summary.json"
            if not path.exists():
                pending.append(f"{corpus}/{language}/seed{seed}")
                if (run / "started.json").exists():
                    attempts.append(str(run.relative_to(root)))
                continue
            summary = _json(path)
            signature = {"config_sha256": fingerprint(config), "tokenizer_sha256": sha256(directory / "tokenizers/cohesion.json"),
                         "train_sha256": manifest["splits"]["train"]["sha256"],
                         "model_dev_sha256": manifest["splits"]["model_dev"]["sha256"], "seed": seed}
            if summary["signature"] != signature or summary["checkpoint_sha256"] != sha256(run / "model.pt"):
                raise ValueError("Una corrida de cohesión no coincide con sus artefactos")
            final = summary["history"][-1]
            row = {"corpus": corpus, "language": language, "model_seed": seed, "bpb": final["val_bpb"],
                   "loss_cv": final["val_loss_cv"], "train_bytes": final["train_bytes"],
                   "train_flops": final["train_flops"], "seconds": final["seconds"]}
            rows.append(row)
            attempts.extend(str(p.relative_to(root)) for p in (run / "previous_attempts").glob("*.json"))
            for control in controls["rows"]:
                if (control["corpus"], control["language"], control["model_seed"]) == (corpus, language, seed):
                    if control["train_bytes"] != row["train_bytes"]:
                        raise AssertionError("Exposición desigual respecto de los controles")
                    comparisons.append({**row, "control": control["variant"], "control_bpb": control["bpb"],
                                        "bpb_change_percent": 100 * (row["bpb"] / control["bpb"] - 1),
                                        "flops_ratio": row["train_flops"] / control["train_flops"]})
    descriptive = []
    for c in config["conditions"]:
        controls_in_condition = sorted({r["control"] for r in comparisons if (r["corpus"], r["language"]) == (c["corpus"], c["language"])})
        for name in controls_in_condition:
            values = [r["bpb_change_percent"] for r in comparisons if (r["corpus"], r["language"], r["control"]) == (c["corpus"], c["language"], name)]
            descriptive.append({"corpus": c["corpus"], "language": c["language"], "control": name, "model_replicates": len(values),
                                "mean_bpb_change_percent": statistics.mean(values),
                                "sd_bpb_change_percent": statistics.stdev(values) if len(values) > 1 else None,
                                "wins": sum(v < 0 for v in values)})
    return {"status": "completo" if len(rows) == expected else "parcial", "completed": len(rows), "expected": expected,
            "prepared": prepared, "rows": rows, "comparisons": comparisons, "descriptive": descriptive, "pending": pending,
            "code_changes_since_training": changes, "incomplete_attempts": attempts,
            "new_model_train_bytes": sum(r["train_bytes"] for r in rows),
            "new_model_train_flops": sum(r["train_flops"] for r in rows),
            "new_model_seconds": sum(r["seconds"] for r in rows),
            "preparation_seconds": sum(r["seconds"] for r in prepared)}
