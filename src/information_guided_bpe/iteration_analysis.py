"""Lectura de resultados congelados sin volver a consultar textos de reserva."""

import json
from pathlib import Path
import statistics

from .corpora import sha256
from .iteration import fingerprint


def collect_iteration(root: Path, experiment="iteration_v2"):
    """Separar resultados de selección y de evaluación posterior.

    Se verifican firma del protocolo, hashes de particiones y pesos iniciales.
    Solo se leen métricas de confirmation ya persistidas; no se evalúan modelos.
    """
    output = root / "outputs" / experiment
    protocol = json.loads((output / "protocol.json").read_text())
    config = protocol["config"]
    if fingerprint(config) != protocol["config_sha256"]:
        raise ValueError("Cambió el protocolo registrado")
    freeze_path = output / "freeze.json"
    freeze = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
    if freeze is not None and (freeze["config_sha256"] != fingerprint(config) or freeze["protocol_sha256"] != sha256(output / "protocol.json")):
        raise ValueError("No coincide la selección congelada")
    manifests = {}
    orders, screens, developments, models, confirmations = [], [], [], [], []
    for corpus in config["corpora"]:
        base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / experiment
        manifest = json.loads((base / "manifest.json").read_text())
        manifests[corpus] = manifest
        reserved = set(manifest["splits"]["confirmation"]["original_groups"])
        if reserved & set(manifest["previous_exposed_groups"]):
            raise AssertionError("La reserva tiene grupos expuestos previamente")
        # Hashes identifican los datos, sin cargar su contenido para análisis.
        if freeze is not None and freeze["data_hashes"][corpus] != {s: row["sha256"] for s, row in manifest["splits"].items()}:
            raise ValueError("Cambió el manifiesto de selección")
        for language in config["languages"]:
            directory = output / corpus / language
            order_path = directory / "orders.json"
            if order_path.exists():
                orders.extend({"corpus": corpus, "language": language, **row} for row in json.loads(order_path.read_text()))
            screen_path = directory / "tokenizer_screen.json"
            if screen_path.exists():
                screen = json.loads(screen_path.read_text())
                screens.extend({"corpus": corpus, "language": language, **row} for row in screen["candidates"])
            development_path = directory / "development.json"
            if development_path.exists():
                developments.append(json.loads(development_path.read_text()))
            for path in sorted((directory / "models").glob("*/summary.json")):
                summary = json.loads(path.read_text())
                if summary["signature"]["config_sha256"] != fingerprint(config):
                    raise ValueError("Una corrida usa otra configuración")
                models.append(summary)
            confirmation_path = directory / "confirmation.json"
            if confirmation_path.exists():
                confirmation = json.loads(confirmation_path.read_text())
                if freeze is None or confirmation["freeze_sha256"] != sha256(freeze_path):
                    raise ValueError("La reserva no corresponde a la selección congelada")
                frozen = next(c for c in freeze["conditions"] if c["corpus"] == corpus and c["language"] == language)
                if confirmation["winner"] != frozen["winner"]:
                    raise ValueError("Se cambió el ganador tras abrir la reserva")
                confirmations.append(confirmation)
    summaries = []
    for condition in confirmations:
        pairs = condition["pairs"]
        ratios = [p["bpb_ratio"] for p in pairs]
        summaries.append({
            "corpus": condition["corpus"], "language": condition["language"],
            "order": condition["winner"]["order"], "alpha": condition["winner"]["alpha"],
            "seeds": [p["seed"] for p in pairs], "ratio_mean": statistics.mean(ratios),
            "ratio_min": min(ratios), "ratio_max": max(ratios), "wins": sum(r < 1 for r in ratios),
            "bpe_bpb": statistics.mean(p["bpe_bpb"] for p in pairs),
            "information_bpb": statistics.mean(p["information_bpb"] for p in pairs),
            "tokens_ratio": statistics.mean(p["tokens_per_byte_ratio"] for p in pairs),
            "flops_ratio": statistics.mean(p["flops_ratio"] for p in pairs),
            "reserved_groups": len(condition["reservation_groups"]),
        })
    expected = len(config["corpora"]) * len(config["languages"])
    notes_path = output / "execution_notes.json"
    return {"config": config, "data": manifests, "orders": orders, "screens": screens,
            "development": developments, "models": models, "confirmation": confirmations,
            "summary": summaries, "frozen": freeze is not None,
            "complete": len(confirmations) == expected,
            "execution_notes": json.loads(notes_path.read_text()) if notes_path.exists() else {},
            "total_model_train_bytes": sum(m["history"][-1]["train_bytes"] for m in models),
            "total_model_train_flops": sum(m["history"][-1]["train_flops"] for m in models),
            "summed_model_seconds": sum(m["history"][-1]["seconds"] for m in models)}


def audit_selected_types(root: Path, experiment="iteration_v2"):
    """Auditoría posterior en train; no consulta ni optimiza sobre la reserva.

    Una señal de bytes más predictiva puede tener mayor variación contextual,
    que se pierde al promediar por tipos. Se cuantifica la aproximación para
    BPE y la variante ya congelada; no se modifica ninguna elección.
    """
    import gc
    from .information import audit_type_approximation, crossfit_information, token_information_metrics
    from .iteration import load_tokenizer
    from .iteration_data import read_split
    report = collect_iteration(root, experiment)
    if not report["frozen"]:
        raise ValueError("La auditoría de variantes seleccionadas requiere congelar primero")
    output = root / "outputs" / experiment
    path = output / "type_audit.json"
    freeze_hash = sha256(output / "freeze.json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["freeze_sha256"] != freeze_hash:
            raise ValueError("Cambió la selección auditada")
        return saved
    rows = []
    config = report["config"]
    for condition in report["development"]:
        corpus, language = condition["corpus"], condition["language"]
        directory = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / experiment
        manifest = report["data"][corpus]
        records = read_split(directory, manifest, "train")
        documents = [r["texts"][language] for r in records]
        signal = crossfit_information(documents, [r["group"] for r in records], order=condition["order"], **config["ngram"])
        for name in ("bpe", condition["winner"]["name"]):
            tokenizer = load_tokenizer(output / corpus / language / "tokenizers" / f"{name}.json")
            approximate = token_information_metrics(tokenizer, documents, type_means=signal.type_means)
            exact = token_information_metrics(tokenizer, documents, occurrence_scores=signal.occurrence_scores)
            audit = audit_type_approximation(tokenizer, documents, signal)
            errors = [abs(row["relative_error"]) for row in audit["rows"] if row["relative_error"] is not None]
            rows.append({"corpus": corpus, "language": language, "variant": name, "order": condition["order"],
                         "cv_type_mean": approximate["cv"], "cv_occurrence": exact["cv"],
                         "relative_s2_error": approximate["s2"] / exact["s2"] - 1,
                         "p_mean_absolute_relative_error": statistics.mean(errors) if errors else None,
                         "p_max_absolute_relative_error": max(errors) if errors else None,
                         "sample_documents": len(audit["documents"]), "audited_merges": len(errors)})
        del signal
        gc.collect()
    saved = {"freeze_sha256": freeze_hash, "scope": "auditoría posterior, exclusivamente en train", "rows": rows}
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False))
    return saved


def audit_segmentations(root: Path, experiment="iteration_v2"):
    """Comparar piezas y fronteras en train/desarrollo, nunca en reserva.

    Vocabularios con las mismas piezas pueden diferir solo en numeración de
    IDs. Con inicialización por ID, eso cambia el vector inicial de una misma
    pieza y puede producir diferencias de entrenamiento sin cambiar fronteras.
    """
    from .iteration import load_tokenizer
    from .iteration_data import read_split
    report = collect_iteration(root, experiment)
    if not report["frozen"]:
        raise ValueError("Congelar selección antes de la auditoría posterior")
    output = root / "outputs" / experiment
    path = output / "segmentation_audit.json"
    digest = sha256(output / "freeze.json")
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["freeze_sha256"] != digest:
            raise ValueError("Cambió la selección auditada")
        return saved
    result = []
    for condition in report["development"]:
        corpus, language = condition["corpus"], condition["language"]
        token_dir = output / corpus / language / "tokenizers"
        a = load_tokenizer(token_dir / "bpe.json")
        b = load_tokenizer(token_dir / f"{condition['winner']['name']}.json")
        directory = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / experiment
        manifest = report["data"][corpus]
        splits = {}
        for split in ("train", "signal_dev", "model_dev"):
            records = read_split(directory, manifest, split)
            different_boundaries = different_ids = 0
            for record in records:
                text = record["texts"][language]
                first, second = a.encode(text), b.encode(text)
                different_ids += first != second
                different_boundaries += ([a.vocabulary[i] for i in first] != [b.vocabulary[i] for i in second])
            splits[split] = {"documents": len(records), "different_piece_sequences": different_boundaries,
                             "different_id_sequences": different_ids}
        result.append({"corpus": corpus, "language": language, "winner": condition["winner"]["name"],
                       "same_piece_vocabulary": set(a.vocabulary) == set(b.vocabulary),
                       "shared_piece_types": len(set(a.vocabulary) & set(b.vocabulary)),
                       "same_piece_at_same_id": sum(x == y for x, y in zip(a.vocabulary, b.vocabulary)), "splits": splits})
    saved = {"freeze_sha256": digest, "scope": "solo train/desarrollo; sin lectura de reserva", "rows": result}
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False))
    return saved
