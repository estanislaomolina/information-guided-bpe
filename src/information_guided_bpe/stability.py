"""Estabilidad del piloto con reglas/tokenizadores fijos y seis semillas.

Se agregan semillas 3/4/5; se reutilizan 0/1/2. model_dev y signal_dev se
evalúan por separado y por grupo, sin abrir confirmation. signal_dev ya se
usó para seleccionar la señal: aquí es desarrollo adicional, no reserva nueva.
No se ajustan tokenizadores ni hiperparámetros en este módulo.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import time

import torch

from .cohesion_experiment import collect_cohesion
from .corpora import sha256
from .experiment import _write_json
from .iteration import _base, _train_variant, fingerprint, load_tokenizer
from .iteration_data import read_split
from .lm import GPT, GPTConfig, encode_documents, evaluate, token_byte_lengths
from .replication import collect_replication


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_stability_protocol(root, settings):
    """Verificar las 84 corridas históricas y fijar los nuevos recursos."""
    root = Path(root)
    if len({settings["experiment"], settings["reference_experiment"], settings["cohesion_experiment"]}) != 3:
        raise ValueError("La estabilidad requiere una salida nueva")
    if settings["historical_seeds"] != [0, 1, 2] or settings["new_seeds"] != [3, 4, 5]:
        raise ValueError("Este protocolo fija cohortes 0/1/2 y 3/4/5, sin selección de semillas")
    if any(type(seed) is not int for seed in settings["historical_seeds"] + settings["new_seeds"]):
        raise ValueError("Las semillas deben ser enteros")
    if settings["evaluation_splits"] != ["model_dev", "signal_dev"]:
        raise ValueError("Evaluar ambos desarrollos por separado; no admitir reserva")
    reference_settings = _json(root / "configs/replication_v3.json")
    cohesion_settings = _json(root / "configs/cohesion_v1.json")
    if (reference_settings["experiment"] != settings["reference_experiment"]
            or cohesion_settings["experiment"] != settings["cohesion_experiment"]):
        raise ValueError("No coinciden los experimentos históricos")
    reference = collect_replication(root, reference_settings, allow_code_changes=True)
    cohesion = collect_cohesion(root, cohesion_settings, allow_code_changes=True)
    if reference["status"] != "completo" or cohesion["status"] != "completo":
        raise ValueError("Completar y verificar los 72+12 modelos históricos antes de replicar")
    source_base = root / "outputs" / settings["cohesion_experiment"]
    source = _json(source_base / "protocol.json")["config"]
    requested = [(c["corpus"], c["language"]) for c in settings["conditions"]]
    available = [(c["corpus"], c["language"]) for c in source["conditions"]]
    if len(set(requested)) != len(requested) or set(requested) != set(available):
        raise ValueError("Conservar las cuatro condiciones de la comparación")
    variants = ["bpe", "bpe_a", "information", "cohesion"] + [f"random_s{s}" for s in reference_settings["random_tokenizer_seeds"]]
    models, tokenizers = {}, {}
    for c in source["conditions"]:
        corpus, language = c["corpus"], c["language"]
        for name in variants:
            experiment = settings["cohesion_experiment"] if name == "cohesion" else settings["reference_experiment"]
            directory = root / "outputs" / experiment / corpus / language
            token = directory / "tokenizers" / f"{name}.json"
            tokenizers[str(token.relative_to(root))] = sha256(token)
            for seed in settings["historical_seeds"]:
                path = directory / "models" / f"{name}_seed{seed}" / "summary.json"
                models[str(path.relative_to(root))] = sha256(path)
    config = {
        **settings, "conditions": [next(c for c in source["conditions"] if (c["corpus"], c["language"]) == k) for k in requested],
        "variants": variants, "source_experiment": source["source_experiment"],
        **{key: source[key] for key in ("model", "training", "initialization", "vocabulary_size", "device", "threads", "runtime")},
        "source_data": source["source_inputs"], "historical_summaries_sha256": models,
        "tokenizers_sha256": tokenizers,
        "source_protocols_sha256": {experiment: sha256(root / "outputs" / experiment / "protocol.json")
                                    for experiment in (settings["reference_experiment"], settings["cohesion_experiment"])},
        "implementation": {p.name: sha256(p) for p in sorted((root / "src/information_guided_bpe").glob("*.py"))},
        "evaluation": "flujo por split y reinicio por grupo; cohortes separadas; todas vs BPE y CV/cohesión vs demás controles",
        "scope": "estabilidad exploratoria; signal_dev reutilizado, no evaluación independiente ni selección",
    }
    return config


def audit_development(records):
    """Comprobar separación por grupos y copias exactas normalizadas.

    Recibe solo train y ambos desarrollos. El agrupamiento fuente ya une
    componentes antes de dividir; esta auditoría detecta violaciones en las
    entradas efectivamente usadas. No demuestra ausencia de paráfrasis/eventos
    relacionados ni de exposición en pilotos históricos anteriores a v2.
    """
    if set(records) != {"train", "model_dev", "signal_dev"}:
        raise ValueError("La auditoría solo admite train y los dos desarrollos")
    group_owner, text_owner = {}, {}
    result = {}
    for split, rows in records.items():
        groups = set()
        for row in rows:
            group = row["group"]
            if group in group_owner and group_owner[group] != split:
                raise ValueError("Un grupo cruza entrenamiento/desarrollo")
            group_owner[group] = split
            groups.add(group)
            for language, text in row["texts"].items():
                key = (language, " ".join(text.casefold().split()))
                if key in text_owner and text_owner[key] != split:
                    raise ValueError("Una copia normalizada cruza particiones")
                text_owner[key] = split
        if not groups:
            raise ValueError("Cada partición debe tener grupos")
        result[split] = {"groups": sorted(groups), "documents": len(rows),
                         "bytes": {language: sum(len(row["texts"][language].encode("utf-8")) for row in rows)
                                   for language in rows[0]["texts"]}}
    return result


def _data(root, config, corpus):
    base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["source_experiment"]
    return base, _json(base / "manifest.json")


def _token_path(root, config, corpus, language, name):
    experiment = config["cohesion_experiment"] if name == "cohesion" else config["reference_experiment"]
    return root / "outputs" / experiment / corpus / language / "tokenizers" / f"{name}.json"


def _model_path(root, config, corpus, language, name, seed):
    historical = seed in config["historical_seeds"]
    experiment = (config["cohesion_experiment"] if name == "cohesion" else config["reference_experiment"]) if historical else config["experiment"]
    return root / "outputs" / experiment / corpus / language / "models" / f"{name}_seed{seed}"


def _summary(root, config, corpus, language, name, seed, manifest):
    run = _model_path(root, config, corpus, language, name, seed)
    if not (run / "summary.json").exists():
        return None
    summary = _json(run / "summary.json")
    if sha256(run / "model.pt") != summary["checkpoint_sha256"]:
        raise ValueError("Cambió un checkpoint")
    if seed in config["new_seeds"]:
        signature = {"config_sha256": fingerprint(config), "seed": seed,
                     "tokenizer_sha256": sha256(_token_path(root, config, corpus, language, name)),
                     "train_sha256": manifest["splits"]["train"]["sha256"],
                     "model_dev_sha256": manifest["splits"]["model_dev"]["sha256"]}
        if summary["signature"] != signature:
            raise ValueError("No coincide una corrida nueva")
    return summary


def _archive_attempt(path, marker, completed):
    if (path / marker).exists() and not (path / completed).exists():
        archive = path / "previous_attempts"
        archive.mkdir(exist_ok=True)
        (archive / f"attempt_{len(list(archive.glob('*.json'))):03d}.json").write_bytes((path / marker).read_bytes())


def _prepare(root, config, conditions):
    for corpus in sorted({c["corpus"] for c in conditions}):
        base, manifest = _data(root, config, corpus)
        records = {s: read_split(base, manifest, s) for s in ("train", "model_dev", "signal_dev")}
        audit = audit_development(records)
        for split, values in audit.items():
            if values["bytes"] != manifest["splits"][split]["bytes"]:
                raise AssertionError("Los bytes no coinciden con el manifiesto")
        path = root / "outputs" / config["experiment"] / corpus / "development.json"
        value = {"config_sha256": fingerprint(config), "corpus": corpus, "splits": audit,
                 "signal_dev_status": "desarrollo ya usado para elegir señal; no reserva nueva"}
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and _json(path) != value:
            raise ValueError("Cambió la preparación de desarrollo")
        if not path.exists():
            _write_json(path, value)


def evaluation_signature(root, config, summary, model_path, token_path, manifest):
    """Firmar el modelo y contexto de lectura; ningún resultado elige modelos."""
    return {"config_sha256": fingerprint(config), "checkpoint_sha256": summary["checkpoint_sha256"],
            "summary_sha256": sha256(model_path / "summary.json"), "tokenizer_sha256": sha256(token_path),
            "data_sha256": {s: manifest["splits"][s]["sha256"] for s in config["evaluation_splits"]},
            "context_policy": "flujo original por split; flujo separado por grupo"}


def _evaluate_one(root, config, corpus, language, name, seed, summary, manifest):
    model_path = _model_path(root, config, corpus, language, name, seed)
    token_path = _token_path(root, config, corpus, language, name)
    signature = evaluation_signature(root, config, summary, model_path, token_path, manifest)
    output = root / "outputs" / config["experiment"] / corpus / language / "evaluation" / f"{name}_seed{seed}"
    if (output / "result.json").exists():
        if _json(output / "result.json")["signature"] != signature:
            raise ValueError("Cambió una evaluación completa")
        return
    output.mkdir(parents=True, exist_ok=True)
    _archive_attempt(output, "started.json", "result.json")
    _write_json(output / "started.json", {"signature": signature})
    started = time.perf_counter()
    tokenizer = load_tokenizer(token_path)
    lengths = token_byte_lengths(tokenizer)
    saved = torch.load(model_path / "model.pt", map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**saved["config"])).to(config["device"])
    model.load_state_dict(saved["state_dict"])
    base, _ = _data(root, config, corpus)
    splits = {}
    for split in config["evaluation_splits"]:
        records = read_split(base, manifest, split)
        docs = [r["texts"][language] for r in records]
        total = evaluate(model, encode_documents(tokenizer, docs), lengths, config["training"]["batch_size"], config["device"])
        if total["bytes"] != manifest["splits"][split]["bytes"][language]:
            raise AssertionError("La evaluación omitió bytes")
        if split == "model_dev" and not math.isclose(total["bpb"], summary["history"][-1]["val_bpb"], rel_tol=1e-6, abs_tol=1e-8):
            raise AssertionError("La evaluación completa no reproduce el BPB de entrenamiento")
        groups = defaultdict(list)
        for r in records:
            groups[r["group"]].append(r["texts"][language])
        group_metrics = []
        for group, texts in sorted(groups.items()):
            metrics = evaluate(model, encode_documents(tokenizer, texts), lengths, config["training"]["batch_size"], config["device"])
            if metrics["bytes"] != sum(len(t.encode("utf-8")) for t in texts):
                raise AssertionError("La evaluación por grupo omitió bytes")
            group_metrics.append({"group": group, **metrics})
        splits[split] = {"original_flow": total, "groups": group_metrics}
    _write_json(output / "result.json", {
        "signature": signature, "corpus": corpus, "language": language, "variant": name, "seed": seed,
        "cohort": "históricas" if seed in config["historical_seeds"] else "nuevas",
        "splits": splits, "seconds": time.perf_counter() - started,
        "evaluation_bytes": 2 * sum(v["original_flow"]["bytes"] for v in splits.values()),
    })
    print(f"Evaluado {corpus}/{language}/{name}/seed{seed}: dos desarrollos y sus grupos", flush=True)


def run_stability(root, settings, *, stage="prepare", corpus=None, language=None):
    """Fases explícitas: preparar, leer históricos, entrenar nuevos y evaluar.

    evaluate_existing nunca entrena y solo procesa semillas históricas.
    evaluate admite resultados parciales y lee únicamente modelos completos.
    train añade exactamente las semillas 3/4/5 con los tokenizadores guardados.
    """
    if stage not in {"prepare", "evaluate_existing", "train", "evaluate"}:
        raise ValueError("Etapa desconocida")
    root = Path(root)
    config = resolve_stability_protocol(root, settings)
    conditions = [c for c in config["conditions"] if (corpus is None or c["corpus"] == corpus)
                  and (language is None or c["language"] == language)]
    if not conditions:
        raise ValueError("No hay condiciones bajo ese filtro")
    _base(root, config)
    _prepare(root, config, conditions)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    for c in conditions:
        corpus_name, lang = c["corpus"], c["language"]
        base, manifest = _data(root, config, corpus_name)
        for name in config["variants"]:
            if stage == "train":
                for seed in config["new_seeds"]:
                    out = _model_path(root, config, corpus_name, lang, name, seed)
                    _archive_attempt(out, "started.json", "summary.json")
                    _train_variant(root, config, corpus_name, lang, name, seed, base, manifest,
                                   _token_path(root, config, corpus_name, lang, name))
            elif stage in {"evaluate_existing", "evaluate"}:
                seeds = config["historical_seeds"] if stage == "evaluate_existing" else config["historical_seeds"] + config["new_seeds"]
                for seed in seeds:
                    summary = _summary(root, config, corpus_name, lang, name, seed, manifest)
                    if summary is not None:
                        _evaluate_one(root, config, corpus_name, lang, name, seed, summary, manifest)
    return collect_stability(root, settings)


def paired_group_metrics(variant_rows, baseline_rows):
    """Comparar las MISMAS unidades; separar macro por grupo y micro por byte.

    Se reinicia contexto por grupo para ambas variantes. La micro combina bits
    y bytes de ese esquema; no reproduce el flujo global que cruza grupos.
    """
    variant = {r["group"]: r for r in variant_rows}
    baseline = {r["group"]: r for r in baseline_rows}
    if len(variant) != len(variant_rows) or len(baseline) != len(baseline_rows) or not variant or variant.keys() != baseline.keys():
        raise ValueError("Emparejar los mismos grupos, sin duplicados")
    pairs = []
    for group in sorted(variant):
        a, b = variant[group], baseline[group]
        if (a["bytes"] != b["bytes"] or a["bytes"] <= 0
                or not math.isfinite(a["bpb"]) or not math.isfinite(b["bpb"]) or a["bpb"] <= 0 or b["bpb"] <= 0):
            raise ValueError("Emparejar los mismos bytes y BPB positivos")
        pairs.append({"group": group, "bytes": a["bytes"], "bpb_ratio": a["bpb"] / b["bpb"]})
    return {"groups": len(pairs), "macro_ratio": statistics.mean(p["bpb_ratio"] for p in pairs),
            "micro_ratio": math.fsum(r["bpb"] * r["bytes"] for r in variant_rows) / math.fsum(r["bpb"] * r["bytes"] for r in baseline_rows),
            "pairs": pairs}


def collect_stability(root, settings, *, allow_code_changes=False):
    """Leer cobertura y resultados; conservar nuevas e históricas separadas."""
    root = Path(root)
    count = len(settings["conditions"]) * 7
    new_expected, eval_expected = count * len(settings["new_seeds"]), count * (len(settings["historical_seeds"]) + len(settings["new_seeds"]))
    output = root / "outputs" / settings["experiment"]
    empty = {"status": "pendiente", "new_completed": 0, "new_expected": new_expected,
             "evaluated": 0, "evaluation_expected": eval_expected, "development": [], "evaluations": [],
             "paired": [], "descriptive": [], "code_changes_since_protocol": []}
    if not (output / "protocol.json").exists():
        return empty
    current = resolve_stability_protocol(root, settings)
    policy = _json(output / "protocol.json")
    config = policy["config"]
    changes = sorted(k for k in current["implementation"].keys() | config["implementation"].keys()
                     if current["implementation"].get(k) != config["implementation"].get(k))
    if (policy["config_sha256"] != fingerprint(config)
            or {k: v for k, v in current.items() if k != "implementation"} != {k: v for k, v in config.items() if k != "implementation"}
            or (changes and not allow_code_changes)):
        raise ValueError("Cambió el protocolo de estabilidad o sus entradas")
    new_rows, evaluations, development, attempts = [], [], [], []
    for corpus in sorted({c["corpus"] for c in config["conditions"]}):
        path = output / corpus / "development.json"
        if path.exists():
            item = _json(path)
            if item["config_sha256"] != fingerprint(config):
                raise ValueError("Cambió la preparación")
            development.append(item)
    for c in config["conditions"]:
        corpus, language = c["corpus"], c["language"]
        _, manifest = _data(root, config, corpus)
        for name in config["variants"]:
            for seed in config["historical_seeds"] + config["new_seeds"]:
                model_path = _model_path(root, config, corpus, language, name, seed)
                summary = _summary(root, config, corpus, language, name, seed, manifest)
                if seed in config["new_seeds"]:
                    attempts.extend(str(p.relative_to(root)) for p in (model_path / "previous_attempts").glob("*.json"))
                    if summary is not None:
                        new_rows.append({"corpus": corpus, "language": language, "variant": name, "seed": seed, **summary["history"][-1]})
                    elif (model_path / "started.json").exists():
                        attempts.append(str(model_path.relative_to(root)))
                directory = output / corpus / language / "evaluation" / f"{name}_seed{seed}"
                path = directory / "result.json"
                attempts.extend(str(p.relative_to(root)) for p in (directory / "previous_attempts").glob("*.json"))
                if path.exists():
                    item = _json(path)
                    if summary is None or item["signature"] != evaluation_signature(root, config, summary, model_path, _token_path(root, config, corpus, language, name), manifest):
                        raise ValueError("Cambió el origen de una evaluación")
                    evaluations.append(item)
                elif (directory / "started.json").exists():
                    attempts.append(str(directory.relative_to(root)))
    paired = []
    index = {(r["corpus"], r["language"], r["variant"], r["seed"]): r for r in evaluations}
    for row in evaluations:
        references = ["bpe"]
        if row["variant"] in {"information", "cohesion"}:
            references += [name for name in config["variants"] if name not in {row["variant"], "bpe"}]
        for name in references:
            control = index.get((row["corpus"], row["language"], name, row["seed"]))
            if control is None:
                continue
            for split in config["evaluation_splits"]:
                group_metrics = paired_group_metrics(row["splits"][split]["groups"], control["splits"][split]["groups"])
                paired.append({"corpus": row["corpus"], "language": row["language"], "variant": row["variant"], "control": name,
                               "seed": row["seed"], "cohort": row["cohort"], "split": split, **group_metrics,
                               "original_flow_ratio": row["splits"][split]["original_flow"]["bpb"] / control["splits"][split]["original_flow"]["bpb"]})
    descriptive = []
    for key in sorted({(r["corpus"], r["language"], r["variant"], r["control"], r["split"]) for r in paired}):
        for cohort in ("históricas", "nuevas", "total"):
            rows = [r for r in paired if (r["corpus"], r["language"], r["variant"], r["control"], r["split"]) == key and (cohort == "total" or r["cohort"] == cohort)]
            if not rows:
                continue
            descriptive.append({"corpus": key[0], "language": key[1], "variant": key[2], "control": key[3], "split": key[4], "cohort": cohort,
                                "seeds": len(rows), "groups": rows[0]["groups"],
                                "macro_change_percent": 100 * (statistics.mean(r["macro_ratio"] for r in rows) - 1),
                                "micro_change_percent": 100 * (statistics.mean(r["micro_ratio"] for r in rows) - 1),
                                "original_flow_change_percent": 100 * (statistics.mean(r["original_flow_ratio"] for r in rows) - 1),
                                "sd_macro_change_percent": statistics.stdev(100 * (r["macro_ratio"] - 1) for r in rows) if len(rows) > 1 else None,
                                "macro_wins": sum(r["macro_ratio"] < 1 for r in rows)})
    return {"status": "completo" if len(new_rows) == new_expected and len(evaluations) == eval_expected else "parcial",
            "new_completed": len(new_rows), "new_expected": new_expected, "evaluated": len(evaluations), "evaluation_expected": eval_expected,
            "development": development, "evaluations": evaluations, "paired": paired, "descriptive": descriptive,
            "code_changes_since_protocol": changes, "incomplete_attempts": attempts,
            "new_train_bytes": sum(r["train_bytes"] for r in new_rows), "new_train_flops": sum(r["train_flops"] for r in new_rows),
            "new_train_seconds": sum(r["seconds"] for r in new_rows),
            "evaluation_seconds": sum(r["seconds"] for r in evaluations), "evaluation_bytes": sum(r["evaluation_bytes"] for r in evaluations)}
