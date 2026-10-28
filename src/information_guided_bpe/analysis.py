"""Comparaciones pareadas descriptivas; no convierten tres semillas en evidencia confirmatoria."""

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def load_runs(root: Path, experiments):
    """Leer solo corridas completadas; no cargar checkpoints ni consultar test."""
    return [json.loads(path.read_text()) for experiment in experiments
            for path in sorted((root / "outputs" / experiment).glob("*/summary.json"))]


def paired_comparisons(runs):
    """Verificar igualdad de datos, arquitectura, inicialización y exposición.

    Los cocientes se calculan dentro de cada corpus/idioma/semilla, nunca entre
    BPB brutos de distintos idiomas. El punto por cómputo es el primer batch
    que supera el presupuesto fijo: se informa su desajuste real.
    """
    groups = defaultdict(dict)
    for run in runs:
        if run["tokenizer"] not in {"bpe", "information"}:
            continue
        key = (run.get("corpus", run["config"].get("corpus", "Books")), run["language"], run["seed"])
        if run["tokenizer"] in groups[key]:
            raise ValueError("Hay corridas duplicadas para el mismo par")
        groups[key][run["tokenizer"]] = run
    pairs, pending = [], []
    for key, rules in sorted(groups.items()):
        if set(rules) != {"bpe", "information"}:
            pending.append(key)
            continue
        bpe, info = rules["bpe"], rules["information"]
        for field in ("model", "parameters", "initial_parameters_sha256", "training", "device", "threads"):
            if bpe[field] != info[field]:
                raise ValueError(f"El par {key} no comparte {field}")
        if bpe["signal"] != info["signal"]:
            raise ValueError("Las reglas no comparten la señal de información")
        for split in ("train", "validation"):
            if bpe["data"]["splits"][split]["sha256"] != info["data"]["splits"][split]["sha256"]:
                raise ValueError("Los tokenizadores no recorrieron los mismos documentos")
        a, b = bpe["history"][-1], info["history"][-1]
        for field in ("train_bytes", "val_bytes"):
            if a[field] != b[field]:
                raise ValueError("Los tokenizadores no tuvieron igual exposición/cobertura")
        ma = bpe["information_metrics"]["validation_occurrence"]
        mb = info["information_metrics"]["validation_occurrence"]
        if not math.isclose(ma["s1"], mb["s1"], rel_tol=1e-10):
            raise ValueError("La información total cambió con la segmentación")
        row = {"corpus": key[0], "language": key[1], "seed": key[2],
               "bpe_bpb": a["val_bpb"], "information_bpb": b["val_bpb"],
               "bpb_ratio": b["val_bpb"] / a["val_bpb"],
               "bpb_difference": b["val_bpb"] - a["val_bpb"],
               "tokens_per_byte_ratio": info["tokens_per_byte"]["validation"] / bpe["tokens_per_byte"]["validation"],
               "information_cv_ratio": mb["cv"] / ma["cv"],
               "bpe_information_cv": ma["cv"], "information_information_cv": mb["cv"],
               "loss_cv_ratio": b["val_loss_cv"] / a["val_loss_cv"],
               "flops_ratio": b["train_flops"] / a["train_flops"],
               "compute_bpb_ratio": None, "compute_flops_ratio": None,
               "compute_max_overshoot": None}
        ca = next((r for r in bpe["history"] if r.get("compute_comparison")), None)
        cb = next((r for r in info["history"] if r.get("compute_comparison")), None)
        if ca is not None and cb is not None:
            target = bpe["training"]["comparison_flops"]
            row.update(compute_bpb_ratio=cb["val_bpb"] / ca["val_bpb"],
                       compute_flops_ratio=cb["train_flops"] / ca["train_flops"],
                       compute_max_overshoot=max(ca["train_flops"], cb["train_flops"]) / target - 1)
        pairs.append(row)
    return pairs, pending


def aggregate_comparisons(pairs):
    """Medias y rangos entre semillas pareadas; los rangos no son intervalos de confianza."""
    groups = defaultdict(list)
    for row in pairs:
        groups[(row["corpus"], row["language"])].append(row)
    result = []
    for (corpus, language), rows in sorted(groups.items()):
        summary = {"corpus": corpus, "language": language, "seeds": [r["seed"] for r in rows]}
        for metric in ("bpe_bpb", "information_bpb", "bpb_ratio", "bpb_difference", "tokens_per_byte_ratio",
                       "information_cv_ratio", "loss_cv_ratio", "flops_ratio", "compute_bpb_ratio",
                       "compute_flops_ratio", "compute_max_overshoot"):
            values = [r[metric] for r in rows if r[metric] is not None]
            summary[metric] = statistics.mean(values) if values else None
        ratios = [r["bpb_ratio"] for r in rows]
        summary.update(ratio_min=min(ratios), ratio_max=max(ratios),
                       information_wins=sum(r < 1 for r in ratios),
                       paired_difference_sd=statistics.stdev(r["bpb_difference"] for r in rows) if len(rows) > 1 else None)
        result.append(summary)
    return result


def approximation_audits(root: Path, runs):
    """Completar auditorías por tokenizador, sin repetir entrenamiento neuronal.

    Las primeras corridas de Books se iniciaron antes de agregar la auditoría P.
    Se reconstruye su misma señal desde train y se comprueba la identidad de
    metadatos. Los resúmenes originales se conservan como registro de ejecución.
    """
    from .bpe import BPE, MergeStep
    from .corpora import sha256
    from .information import audit_type_approximation, crossfit_information
    result, signals = [], {}
    seen = set()
    for run in runs:
        corpus = run.get("corpus", run["config"].get("corpus", "Books"))
        key = (corpus, run["language"], run["tokenizer"])
        if key in seen:
            continue
        seen.add(key)
        audit = run["information_metrics"].get("p_audit")
        if audit is None:
            data_root = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / run["data"]["config"]["name"]
            path = data_root / "train.jsonl"
            if sha256(path) != run["data"]["splits"]["train"]["sha256"]:
                raise ValueError("Cambió el corpus de la auditoría")
            if key[:2] not in signals:
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                documents = [r["texts"][run["language"]] for r in rows]
                signal = crossfit_information(documents, [r["group"] for r in rows], **run["config"]["information"]["ngram"])
                if signal.metadata != run["signal"]:
                    raise ValueError("Cambió la estimación cruzada de la auditoría")
                signals[key[:2]] = (documents, signal)
            documents, signal = signals[key[:2]]
            directory = root / "outputs" / run["config"]["experiment"] / f"{run['tokenizer']}_{run['language']}_seed{run['seed']}"
            saved = json.loads((directory / "tokenizer.json").read_text())
            tokenizer = BPE(tuple(bytes.fromhex(piece) for piece in saved["vocabulary_hex"]),
                            tuple(MergeStep(pair=tuple(step["pair"]), **{k: v for k, v in step.items() if k != "pair"}) for step in saved["steps"]))
            audit = audit_type_approximation(tokenizer, documents, signal)
        errors = [abs(row["relative_error"]) for row in audit["rows"] if row["relative_error"] is not None]
        train_metrics = run["information_metrics"]
        exact, approximate = train_metrics["train_occurrence"], train_metrics["train_type_mean"]
        result.append({"corpus": corpus, "language": run["language"], "tokenizer": run["tokenizer"],
                       "documents": len(audit["documents"]), "active_merges": len(errors),
                       "mean_absolute_relative_p_error": statistics.mean(errors) if errors else None,
                       "maximum_absolute_relative_p_error": max(errors) if errors else None,
                       "train_cv_type_mean": approximate["cv"], "train_cv_occurrence": exact["cv"],
                       "relative_s2_error": approximate["s2"] / exact["s2"] - 1})
    return result
