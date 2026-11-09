"""Diagnóstico reproducible de pérdidas existentes, sin entrenar ni abrir test.

Las pérdidas se extraen del flujo ORIGINAL, no de reevaluaciones por grupo.
Se agregan por documento y categorías fijas en bytes para contrastar información
con cada control. El promedio de tres tokenizadores aleatorios se hace dentro de
cada semilla de modelo: no convierte seis semillas en dieciocho réplicas.
Los intervalos son descriptivos, sin selección ni decisión de significación.

Los NPZ, las tablas y los ejemplos con texto quedan en outputs/. El notebook 19
contiene el protocolo, las comprobaciones pequeñas y la interpretación. Cada
corrida congela hashes de configuración, entradas y código antes de evaluar.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from . import bootstrap, categories, token_losses, tokenizers
from .pretokenization import pretokenize

CATEGORIES = ("total", "other", "numbers", "rare_types")


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_config(config: dict) -> None:
    """Restringir la tarea a un desarrollo identificado, con comparadores emparejados."""
    if config["split"] not in ("model_dev", "signal_dev"):
        raise ValueError("Solo se permiten particiones de desarrollo")
    required = {"bpe", "bpe_a", "information", "random_s17", "random_s29", "random_s43"}
    if set(config["variants"]) != required or len(config["variants"]) != len(required):
        raise ValueError("Se requieren BPE, BPE-A, información y los tres controles aleatorios fijos")
    if not config["model_seeds"] or len(set(config["model_seeds"])) != len(config["model_seeds"]):
        raise ValueError("Semillas de modelo no vacías y sin duplicados")
    conditions = [(c["corpus"], c["language"]) for c in config["conditions"]]
    if not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Condiciones no vacías y sin duplicados")
    if any(c not in ("Books", "GlobalVoices") or l not in ("en", "es") for c, l in conditions):
        raise ValueError("Este lector admite los dos corpus e idiomas históricos")
    if config["pretokenization"] != "whitespace":
        raise ValueError("Los checkpoints históricos requieren whitespace")
    if config["rare_max_count"] < 0 or config["threads"] < 1 or config["batch_size"] < 1:
        raise ValueError("Frecuencia no negativa, hilos y batch positivos")
    if config["examples"]["neutral_bpb"] < 0:
        raise ValueError("Tolerancia de neutralidad no negativa")
    if config["bootstrap"]["replicates"] < 100 or config["bootstrap"]["confidence"] != 0.95:
        raise ValueError("Al menos 100 réplicas y confianza 0,95 para la sensibilidad t")


def paths(root: Path, config: dict, corpus: str, language: str, variant: str, seed: int) -> dict:
    data = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["data_experiment"]
    origin = config["reference_experiment"] if seed in config["historical_seeds"] else config["stability_experiment"]
    model = root / "outputs" / origin / corpus / language / "models" / f"{variant}_seed{seed}"
    return {"data": data, "model": model / "model.pt", "summary": model / "summary.json",
            "tokenizer": root / "outputs" / config["reference_experiment"] / corpus / language / "tokenizers" / f"{variant}.json",
            "evaluation": root / "outputs" / config["stability_experiment"] / corpus / language / "evaluation" / f"{variant}_seed{seed}" / "result.json"}


def freeze(root: Path, config: dict) -> dict:
    """Verificar todas las entradas y escribir el protocolo antes de extraer pérdidas.

    Una firma distinta requiere otro output_root, nunca reutiliza resultados
    incompatibles. No se recorren ni hashean archivos de confirmation.
    """
    import torch
    validate_config(config)
    inputs = {}
    for condition in config["conditions"]:
        for variant in config["variants"]:
            for seed in config["model_seeds"]:
                located = paths(root, config, **condition, variant=variant, seed=seed)
                files = [located[k] for k in ("model", "summary", "tokenizer", "evaluation")]
                files += [located["data"] / name for name in ("manifest.json", "train.jsonl", f"{config['split']}.jsonl")]
                for path in files:
                    key = str(path.relative_to(root))
                    if key not in inputs:
                        inputs[key] = _sha(path)
    source_names = ("survey/category_diagnostics.py", "survey/categories.py", "survey/token_losses.py",
                    "survey/bootstrap.py", "survey/tokenizers.py", "survey/pretokenization.py",
                    "lm.py", "bpe.py", "iteration.py", "iteration_data.py", "corpora.py")
    code = {name: _sha(root / "src" / "information_guided_bpe" / name) for name in source_names}
    protocol = {"config": config, "inputs": inputs, "code": code,
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)}}
    protocol["sha256"] = fingerprint(protocol)
    output = root / config["output_root"] / "protocol.json"
    if output.exists() and json.loads(output.read_text()) != protocol:
        raise ValueError("Cambió el protocolo, las entradas, el código o el entorno; usar otro output_root")
    _write(output, protocol)
    return protocol


def _documents(root, config, condition):
    from ..iteration_data import read_split
    data = paths(root, config, **condition, variant="bpe", seed=config["model_seeds"][0])["data"]
    manifest = json.loads((data / "manifest.json").read_text())
    train = read_split(data, manifest, "train")
    rows = read_split(data, manifest, config["split"])
    language = condition["language"]
    docs = [r["texts"][language] for r in rows]
    counts = Counter(p for r in train for p in pretokenize(r["texts"][language], config["pretokenization"]))
    detectors = {"numbers": categories.numbers,
                 "rare_types": categories.rare_types(counts, config["rare_max_count"], config["pretokenization"])}
    labels = [categories.label_bytes(d, detectors) for d in docs]
    sizes = np.array([[len(label), *np.bincount(label, minlength=3)] for label in labels], dtype=np.int64)
    assert np.array_equal(sizes[:, 0], sizes[:, 1:].sum(axis=1))
    return docs, rows, labels, sizes


def aggregate_documents(records: dict, labels: list[np.ndarray]) -> np.ndarray:
    """Bits por documento × categoría, conservando el flujo y todos sus bits.

    La pérdida de un token se distribuye por bytes cuando cruza categorías;
    es una convención de atribución, no una probabilidad observada por byte.
    """
    token_losses.check_records(records, [len(label) for label in labels])
    bits = np.zeros((len(labels), len(CATEGORIES)), dtype=np.float64)
    bits[:, 0] = np.bincount(records["doc"], weights=records["loss_bits"], minlength=len(labels))
    for d, label in enumerate(labels):
        selected = records["doc"] == d
        start, end = records["byte_start"][selected], records["byte_end"][selected]
        for k in range(3):
            prefix = np.r_[0, np.cumsum(label == k)]
            bits[d, k + 1] = np.sum(records["loss_bits"][selected] * (prefix[end] - prefix[start]) / (end - start))
    if not np.allclose(bits[:, 0], bits[:, 1:].sum(axis=1), rtol=1e-12, atol=1e-10):
        raise AssertionError("La descomposición no conserva bits por documento")
    return bits


def _evaluate_one(root, config, condition, variant, seed, docs, protocol):
    import torch
    from ..iteration import load_tokenizer
    from .. import lm
    located = paths(root, config, **condition, variant=variant, seed=seed)
    summary = json.loads(located["summary"].read_text())
    inputs = protocol["inputs"]
    digest = lambda name: inputs[str(located[name].relative_to(root))]
    if summary["checkpoint_sha256"] != digest("model") or summary["signature"]["tokenizer_sha256"] != digest("tokenizer"):
        raise ValueError("Checkpoint/tokenizador no corresponde al resumen histórico")
    manifest = json.loads((located["data"] / "manifest.json").read_text())
    if summary["signature"]["train_sha256"] != manifest["splits"]["train"]["sha256"]:
        raise ValueError("El modelo no corresponde al train declarado")
    if summary["signature"]["model_dev_sha256"] != manifest["splits"]["model_dev"]["sha256"]:
        raise ValueError("El modelo no corresponde al desarrollo declarado")
    cache = root / config["output_root"] / condition["corpus"] / condition["language"] / f"{variant}_seed{seed}.npz"
    tokenizer = load_tokenizer(located["tokenizer"])
    if cache.exists():
        records, metadata = token_losses.load_records(cache)
        if metadata.get("protocol_sha256") != protocol["sha256"]:
            raise ValueError("Caché incompatible con el protocolo")
        reused = True
    else:
        checkpoint = torch.load(located["model"], map_location="cpu", weights_only=True)
        model = lm.GPT(lm.GPTConfig(**checkpoint["config"])).to(config["device"])
        model.load_state_dict(checkpoint["state_dict"])
        stream = tokenizers.encode_documents(tokenizer, docs)
        records = token_losses.evaluate_tokens(model, stream, lm.token_byte_lengths(tokenizer),
                                              config["batch_size"], config["device"], verify=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        token_losses.save_records(cache, records, protocol_sha256=protocol["sha256"], verified=True,
                                  checkpoint_sha256=digest("model"), tokenizer_sha256=digest("tokenizer"))
        reused = False
    token_losses.check_records(records, [len(d.encode("utf-8")) for d in docs])
    # Revisar cada pieza, no solo la cobertura total del documento.
    byte_docs = [d.encode("utf-8") for d in docs]
    for token, d, start, end in zip(records["token_id"], records["doc"], records["byte_start"], records["byte_end"]):
        if byte_docs[d][start:end] != tokenizer.vocabulary[token]:
            raise AssertionError("Una pieza no coincide con los bytes del documento")
    historical = json.loads(located["evaluation"].read_text())["splits"][config["split"]]["original_flow"]
    bpb = token_losses.bits_per_byte(records)
    if not (math.isclose(bpb, historical["bpb"], rel_tol=1e-6, abs_tol=1e-8)
            and math.isclose(token_losses.loss_cv(records), historical["loss_cv"], rel_tol=1e-6)
            and len(records["loss_bits"]) == historical["tokens"]
            and sum(map(len, byte_docs)) == historical["bytes"]):
        raise AssertionError("La evaluación no reproduce las métricas históricas")
    return records, {"variant": variant, "model_seed": seed, "bpb": bpb,
                     "bpb_error": bpb - historical["bpb"], "tokens": historical["tokens"], "bytes": historical["bytes"],
                     "train_bytes": summary["history"][-1]["train_bytes"],
                     "train_flops": summary["history"][-1]["train_flops"], "reused": reused}


def extract(root: Path, config: dict, progress=print) -> dict:
    """Congelar el protocolo y completar/reutilizar las evaluaciones existentes."""
    import torch
    root = Path(root)
    protocol = freeze(root, config)
    torch.set_num_threads(config["threads"])
    output = root / config["output_root"]
    runs = []
    started = time.perf_counter()
    for condition in config["conditions"]:
        docs, rows, labels, sizes = _documents(root, config, condition)
        bits = np.zeros((len(config["variants"]), len(config["model_seeds"]), len(docs), len(CATEGORIES)))
        for v, variant in enumerate(config["variants"]):
            for s, seed in enumerate(config["model_seeds"]):
                records, metrics = _evaluate_one(root, config, condition, variant, seed, docs, protocol)
                bits[v, s] = aggregate_documents(records, labels)
                runs.append({**condition, **metrics})
            progress(f"{condition['corpus']}/{condition['language']} {variant}: {len(config['model_seeds'])} semillas verificadas ({len(runs)} corridas)")
        exposures = {r["train_bytes"] for r in runs if all(r[k] == value for k, value in condition.items())}
        if len(exposures) != 1:
            raise AssertionError("Las variantes no tienen igual exposición a bytes de train")
        np.savez_compressed(output / condition["corpus"] / condition["language"] / "documents.npz",
                            bits=bits, bytes=sizes, groups=np.array([str(r["group"]) for r in rows]),
                            document_id=np.array([hashlib.sha256(d.encode()).hexdigest() for d in docs]),
                            protocol_sha256=np.array(protocol["sha256"]))
    result = {"protocol_sha256": protocol["sha256"], "runs": runs, "evaluations": len(runs),
              "seconds": time.perf_counter() - started, "reused": sum(r["reused"] for r in runs)}
    _write(output / "extraction.json", result)
    return result


def contrasts(bits: np.ndarray, sizes: np.ndarray, groups, config: dict, condition: dict) -> list[dict]:
    """Información frente a cada control y a su media emparejada; IC exploratorios.

    En categorías escasas se remuestrean los documentos que contienen bytes de
    la categoría. No se fabrican BPB para categorías sin soporte. No se declara
    significación ni se corrige multiplicidad: son contrastes de desarrollo.
    """
    variants = config["variants"]
    info = bits[variants.index("information")]
    controls = {v: bits[variants.index(v)] for v in variants if v != "information"}
    controls["random_mean"] = np.mean([controls[v] for v in controls if v.startswith("random_s")], axis=0)
    rows = []
    for baseline, base in controls.items():
        for k, category in enumerate(CATEGORIES):
            keep = sizes[:, k] > 0
            if not keep.any():
                rows.append({**condition, "baseline": baseline, "category": category, "bytes": 0, "documents": 0,
                             "delta_bpb": None, "ratio": None, "warnings": ["Categoría sin bytes"]})
                continue
            a, b = info[:, keep, k], base[:, keep, k]
            nbytes = int(sizes[keep, k].sum())
            per_seed_delta = (a.sum(axis=1) - b.sum(axis=1)) / nbytes
            options = config["bootstrap"]
            rng_seed = int(fingerprint([options["seed"], condition, baseline, category])[:8], 16)
            assessed = bootstrap.assess_ratio(a, b, clusters=np.asarray(groups)[keep], replicates=options["replicates"],
                                             confidence=options["confidence"], seed=rng_seed)
            doc_delta = (a.mean(axis=0) - b.mean(axis=0)) / sizes[keep, k]
            rows.append({**condition, "baseline": baseline, "category": category, "bytes": nbytes,
                         "documents": int(keep.sum()), "groups": assessed["n_clusters"],
                         "info_bpb": float(a.sum() / (len(a) * nbytes)), "base_bpb": float(b.sum() / (len(b) * nbytes)),
                         "delta_bpb": float(per_seed_delta.mean()), "ratio": assessed["ratio"],
                         "ratio_lower": assessed["conservative"]["lower"], "ratio_upper": assessed["conservative"]["upper"],
                         "seed_deltas": per_seed_delta.tolist(), "seeds_improved": int((per_seed_delta < 0).sum()),
                         "documents_improved": int((doc_delta < -config["examples"]["neutral_bpb"]).sum()),
                         "documents_worsened": int((doc_delta > config["examples"]["neutral_bpb"]).sum()),
                         "documents_neutral": int((abs(doc_delta) <= config["examples"]["neutral_bpb"]).sum()),
                         "warnings": assessed["warnings"]})
    return rows


def choose_examples(deltas: np.ndarray, identities, *, tolerance: float, seed: int) -> list[dict]:
    """Un documento por signo, elegido por hash, sin buscar el efecto más grande.

    La neutralidad es una tolerancia descriptiva fijada antes de ejecutar, no
    equivalencia estadística. Los estratos vacíos se informan sin reemplazarlos.
    """
    result = []
    for name, mask in (("mejora", deltas < -tolerance), ("empeora", deltas > tolerance),
                       ("neutro", abs(deltas) <= tolerance)):
        candidates = np.flatnonzero(mask)
        chosen = min(candidates, key=lambda i: (fingerprint([seed, str(identities[i])]), int(i))) if len(candidates) else None
        result.append({"stratum": name, "eligible_documents": len(candidates), "doc": int(chosen) if chosen is not None else None})
    return result


def _span_bits(records, doc: int, start: int, end: int) -> float:
    mask = (records["doc"] == doc) & (records["byte_start"] < end) & (records["byte_end"] > start)
    left, right = records["byte_start"][mask], records["byte_end"][mask]
    width = np.minimum(right, end) - np.maximum(left, start)
    return float(np.sum(records["loss_bits"][mask] * width / (right - left)))


def examples(root: Path, config: dict, condition: dict, bits, sizes, identities, groups) -> list[dict]:
    """Ejemplos LOCALES con contexto, piezas y pérdidas de todas las variantes.

    Elegir documentos por signo medio info−BPE; dentro de cada documento,
    elegir un bloque por categoría por hash independiente del efecto local.
    El signo del bloque puede diferir del documento. Publicar solo resúmenes
    sin texto del corpus; el JSON con contextos permanece en outputs/.
    """
    from ..iteration import load_tokenizer
    docs, _, labels, _ = _documents(root, config, condition)
    variants = config["variants"]
    delta = (bits[variants.index("information"), :, :, 0].mean(axis=0)
             - bits[variants.index("bpe"), :, :, 0].mean(axis=0)) / sizes[:, 0]
    choices = choose_examples(delta, identities, tolerance=config["examples"]["neutral_bpb"], seed=config["examples"]["selection_seed"])
    output = root / config["output_root"] / condition["corpus"] / condition["language"]
    result = []
    for choice in choices:
        if choice["doc"] is None:
            result.append({**condition, **choice, "examples": []})
            continue
        d = choice["doc"]
        raw = docs[d].encode("utf-8")
        spans = []
        start = 0
        for part in pretokenize(docs[d], config["pretokenization"]):
            end = start + len(part)
            if part.strip():
                label = int(np.bincount(labels[d][start:end], minlength=3).argmax())
                spans.append((start, end, label))
            start = end
        fragments = []
        for k, name in enumerate(CATEGORIES[1:]):
            candidates = [span for span in spans if span[2] == k]
            if not candidates:
                continue
            start, end, _ = min(candidates, key=lambda s: fingerprint([config["examples"]["selection_seed"], str(identities[d]), s[0]]))
            radius = config["examples"]["context_bytes"]
            item = {"category": name, "byte_start": start, "byte_end": end,
                    "text": raw[start:end].decode("utf-8"),
                    "context": raw[max(0, start-radius):min(len(raw), end+radius)].decode("utf-8", errors="replace"),
                    "variants": {}}
            for variant in variants:
                located = paths(root, config, **condition, variant=variant, seed=config["model_seeds"][0])
                tk = load_tokenizer(located["tokenizer"])
                ids = tk.encode_part(raw[start:end])
                losses = []
                for seed in config["model_seeds"]:
                    records, _ = token_losses.load_records(output / f"{variant}_seed{seed}.npz")
                    losses.append(_span_bits(records, d, start, end) / (end-start))
                item["variants"][variant] = {"pieces_hex": [tk.vocabulary[i].hex() for i in ids],
                                               "bpb_per_seed": losses, "mean_bpb": float(np.mean(losses))}
            fragments.append(item)
        result.append({**condition, **choice, "document_id": str(identities[d]), "group": str(groups[d]),
                       "document_delta_bpb": float(delta[d]), "examples": fragments})
    return result


def analyze(root: Path, config: dict, progress=print) -> dict:
    """Derivar contrastes y ejemplos de pérdidas ya extraídas; no hay inferencia nueva."""
    root = Path(root)
    protocol = freeze(root, config)
    output = root / config["output_root"]
    comparisons, selected = [], []
    for condition in config["conditions"]:
        with np.load(output / condition["corpus"] / condition["language"] / "documents.npz", allow_pickle=False) as data:
            if data["protocol_sha256"].item() != protocol["sha256"]:
                raise ValueError("Agregados de documentos incompatibles")
            bits, sizes, groups, identities = data["bits"], data["bytes"], data["groups"], data["document_id"]
        comparisons += contrasts(bits, sizes, groups, config, condition)
        selected += examples(root, config, condition, bits, sizes, identities, groups)
        progress(f"{condition['corpus']}/{condition['language']}: contrastes y ejemplos completados")
    result = {"protocol_sha256": protocol["sha256"], "intervals": "exploratorios, sin corrección por multiplicidad",
              "comparisons": comparisons, "example_strata": len(selected),
              "example_documents": sum(entry["doc"] is not None for entry in selected)}
    _write(output / "analysis.json", result)
    _write(output / "examples_local.json", selected)
    return result
