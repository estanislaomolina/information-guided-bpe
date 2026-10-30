"""Diagnóstico local de fusiones y error por tipos; no entrena Transformers.

Reproduce estados de las trayectorias BPE e información ya aprendidas. En
cada estado compara criterios sobre el MISMO corpus segmentado y filtra por
ahorro efectivo de train completo. Una muestra fija de train compara medias
por tipo y sorpresas por ocurrencia sin confundir ese error con el muestreo.
"""

from collections import Counter
import gc
import json
import math
from pathlib import Path
import random
import statistics
import time

from .bpe import BPE, _merge, pretokenize
from .bpe_information import candidate_statistics, choose_information_pair
from .corpora import sha256
from .experiment import _write_json
from .information import crossfit_information, token_information_metrics
from .iteration import fingerprint, load_tokenizer
from .iteration_data import read_split
from .replication import collect_replication


def information_cv(n, s1, s2):
    if n < 1 or s1 <= 0:
        raise ValueError("Se requieren tokens e información positiva")
    return math.sqrt(max(0.0, n * s2 / s1**2 - 1))


def occurrence_statistics(states, vocabulary, *, averaged=False):
    """Sumar información por spans, con no superposición por candidato.

    Cada estado contiene IDs actuales, sorpresa original por byte y media por
    tipo por byte. Se mantiene el total al fusionar; solo cambia su reparto.
    No se agregan tipos al usar la señal por ocurrencia.
    """
    n = 0
    totals, squares = [], []
    savings, products = Counter(), Counter()
    for ids, observed, means in states:
        values = means if averaged else observed
        offset, infos = 0, []
        for token in ids:
            size = len(vocabulary[token])
            infos.append(math.fsum(values[offset:offset + size]))
            offset += size
        if offset != len(values) or any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("Se requiere una sorpresa finita no negativa por byte")
        n += len(ids)
        totals.extend(infos)
        squares.extend(v * v for v in infos)
        next_free = {}
        for i, pair in enumerate(zip(ids, ids[1:])):
            if i >= next_free.get(pair, 0):
                savings[pair] += 1
                products[pair] += infos[i] * infos[i + 1]
                next_free[pair] = i + 2
    return n, math.fsum(totals), math.fsum(squares), savings, products


def _sample_states(documents, signal, count, seed):
    indices = sorted(random.Random(seed).sample(range(len(documents)), min(count, len(documents))))
    states = []
    for index in indices:
        offset = 0
        for part in pretokenize(documents[index]):
            states.append((tuple(part), signal.occurrence_scores[index][offset:offset + len(part)], signal.type_means[part]))
            offset += len(part)
    return indices, states


def compare_state(corpus, vocabulary, means, sample, alpha):
    """Comparar ahorro y objetivo informativo en un estado común.

    El candidato aleatorio se representa mediante la media exacta del objetivo
    sobre TODO el conjunto admisible (sin simular otra semilla). El ranking por
    ocurrencia usa solo candidatos de ese conjunto presentes en la muestra.
    Su óptimo es muestral; no estima el óptimo sobre train completo.
    """
    n, s1, s2, savings, products = candidate_statistics(corpus, vocabulary, means)
    counts = Counter()
    for ids, weight in corpus.items():
        for pair in zip(ids, ids[1:]):
            counts[pair] += weight
    if not counts:
        raise ValueError("El estado no tiene candidatos")
    maximum = max(savings.values())
    eligible = sorted(pair for pair in savings if savings[pair] >= alpha * maximum)
    bpe = min(counts, key=lambda pair: (-counts[pair], pair))
    bpe_a = min(savings, key=lambda pair: (-savings[pair], pair))
    selected = choose_information_pair(n, s2, savings, products, alpha)

    def q(pair, total_n=n, total_s2=s2, a=savings, p=products):
        return (total_s2 + 2 * p[pair]) * (total_n - a[pair])

    def cv(pair):
        return information_cv(n - savings[pair], s1, s2 + 2 * products[pair])

    exact = occurrence_statistics(sample, vocabulary)
    approximate = occurrence_statistics(sample, vocabulary, averaged=True)
    en, es1, es2, ea, ep = exact
    an, _, as2, aa, ap = approximate
    if en != an or ea != aa:
        raise AssertionError("Cambiar la señal no puede cambiar el conteo de fusiones")
    supported = [pair for pair in eligible if ea[pair] > 0]
    candidates = []
    for pair in eligible:
        candidates.append({
            "pair_hex": [vocabulary[i].hex() for i in pair], "saved_full": savings[pair],
            "cv_after_full_type": cv(pair), "full_objective": q(pair),
            "sample_occurrences": ea[pair], "sample_p_exact": ep[pair], "sample_p_type": ap[pair],
            "sample_p_relative_error": (ap[pair] / ep[pair] - 1) if ep[pair] else None,
        })
    audit = {"sample_supported": len(supported), "sample_candidates": len(eligible)}
    if supported:
        exact_best = min(supported, key=lambda pair: (q(pair, en, es2, ea, ep), pair))
        sample_best = min(supported, key=lambda pair: (q(pair, an, as2, aa, ap), pair))
        best_value = q(exact_best, en, es2, ea, ep)
        approximate_value = q(sample_best, en, es2, ea, ep)
        audit.update({
            "sample_winner_changes": sample_best != exact_best,
            "sample_type_winner_hex": [vocabulary[i].hex() for i in sample_best],
            "sample_exact_winner_hex": [vocabulary[i].hex() for i in exact_best],
            "sample_objective_regret_percent": 100 * (approximate_value / best_value - 1),
            "sample_cv_exact_before": information_cv(en, es1, es2),
            "sample_cv_exact_after_type_choice": information_cv(en - ea[sample_best], es1, es2 + 2 * ep[sample_best]),
            "sample_cv_exact_after_exact_choice": information_cv(en - ea[exact_best], es1, es2 + 2 * ep[exact_best]),
        })
    return {
        "tokens": n, "a_max": maximum, "admissible": len(eligible),
        "bpe_pair_hex": [vocabulary[i].hex() for i in bpe],
        "information_pair_hex": [vocabulary[i].hex() for i in selected],
        "bpe_a_pair_hex": [vocabulary[i].hex() for i in bpe_a],
        "information_equals_bpe": selected == bpe, "information_equals_bpe_a": selected == bpe_a,
        "information_saved_ratio": savings[selected] / maximum,
        "cv_before": information_cv(n, s1, s2), "cv_after_information": cv(selected),
        "cv_after_bpe": cv(bpe), "cv_after_bpe_a": cv(bpe_a),
        "information_vs_bpe_cv_percent": 100 * (cv(selected) / cv(bpe) - 1),
        "objective_advantage_vs_uniform_percent": 100 * (1 - q(selected) / statistics.mean(q(pair) for pair in eligible)),
        "candidates": candidates, **audit,
    }


def inspect_trajectory(tokenizer, documents, signal, checkpoints, alpha, sample_count, sample_seed, *, verify_information=False):
    """Reproducir fusiones guardadas, sin volver a entrenar el tokenizador."""
    if not checkpoints or min(checkpoints) < 0 or max(checkpoints) >= len(tokenizer.steps):
        raise ValueError("Cada checkpoint debe preceder a una fusión existente")
    indices, sample = _sample_states(documents, signal, sample_count, sample_seed)
    corpus = Counter(tuple(part) for text in documents for part in pretokenize(text))
    rows = []
    for position, step in enumerate(tokenizer.steps[:max(checkpoints) + 1]):
        vocabulary = tokenizer.vocabulary[:256 + position]
        if position in checkpoints:
            row = compare_state(corpus, vocabulary, signal.type_means, sample, alpha)
            actual = [vocabulary[i].hex() for i in step.pair]
            if verify_information and row["information_pair_hex"] != actual:
                raise AssertionError("La reproducción de la señal no recupera la decisión histórica")
            rows.append({"merges_completed": position, "actual_pair_hex": actual, **row})
        updated = Counter()
        for ids, weight in corpus.items():
            updated[_merge(ids, step.pair, step.token_id)] += weight
        corpus = updated
        sample = [(_merge(ids, step.pair, step.token_id), observed, averaged) for ids, observed, averaged in sample]
    return {"sample_document_indices": indices,
            "sample_bytes": sum(len(documents[i].encode("utf-8")) for i in indices), "rows": rows}


def _trace_summary(base, original, winner):
    information = json.loads((original / f"{winner['name']}.json").read_text())["information_steps"]
    tokenizers = {path.stem: load_tokenizer(path) for path in sorted(base.glob("*.json"))}
    bpe = tokenizers["bpe"]
    reference = [(bpe.vocabulary[s.pair[0]], bpe.vocabulary[s.pair[1]]) for s in bpe.steps]
    comparisons = []
    for name, tokenizer in tokenizers.items():
        pairs = [(tokenizer.vocabulary[s.pair[0]], tokenizer.vocabulary[s.pair[1]]) for s in tokenizer.steps]
        prefix = next((i for i, pair in enumerate(pairs) if pair != reference[i]), len(pairs))
        pieces, baseline = set(tokenizer.vocabulary[256:]), set(bpe.vocabulary[256:])
        comparisons.append({"variant": name, "common_merge_prefix_with_bpe": prefix,
                            "learned_piece_jaccard_with_bpe": len(pieces & baseline) / len(pieces | baseline)})
    return {"information_steps": len(information),
            "single_admissible_steps": sum(s["admissible"] == 1 for s in information),
            "steps_sacrificing_savings": sum(s["saved"] < s["a_max"] for s in information),
            "mean_saved_ratio": statistics.mean(s["saved"] / s["a_max"] for s in information),
            "comparisons": comparisons}


def run_merge_diagnostics(root: Path, settings: dict):
    """Registrar y ejecutar un diagnóstico acotado de train, con caché firmada.

    Solo se abre train; las métricas de desarrollo se leen de resultados
    persistidos. No se abre confirmation ni se modifica selección/checkpoints.
    El tiempo es de análisis de CPU; se registran bytes de train y muestra,
    sin equipararlos a exposición de entrenamiento neuronal ni a FLOPs.
    """
    root = Path(root)
    if settings["experiment"] == settings["replication_experiment"]:
        raise ValueError("El diagnóstico necesita su propia salida")
    if settings["sample_documents"] < 1 or len(set(settings["checkpoints"])) != len(settings["checkpoints"]):
        raise ValueError("Se requiere muestra positiva y checkpoints distintos")
    replication_settings = json.loads((root / "configs/replication_v3.json").read_text())
    if replication_settings["experiment"] != settings["replication_experiment"]:
        raise ValueError("La configuración de réplica no coincide")
    replication = collect_replication(root, replication_settings, allow_code_changes=True)
    if replication["status"] != "completo":
        raise ValueError("Completar la matriz de réplicas antes del diagnóstico")
    old_root = root / "outputs" / settings["replication_experiment"]
    config = json.loads((old_root / "protocol.json").read_text())["config"]
    signature = {"settings": settings, "replication_protocol_sha256": sha256(old_root / "protocol.json"),
                 "analysis_code_sha256": sha256(Path(__file__)),
                 "source_code_sha256": {name: sha256(Path(__file__).parent / name) for name in
                                        ("information.py", "bpe.py", "bpe_information.py", "replication.py", "iteration.py", "iteration_data.py")}}
    output = root / "outputs" / settings["experiment"]
    output.mkdir(parents=True, exist_ok=True)
    policy = output / "protocol.json"
    if policy.exists() and json.loads(policy.read_text())["signature"] != signature:
        raise ValueError("Cambió el diagnóstico: usar otro nombre de experimento")
    if not policy.exists():
        _write_json(policy, {"signature": signature, "scope": "diagnóstico posterior de train, sin selección ni reserva"})
    conditions = []
    for condition in config["conditions"]:
        corpus, language, winner = condition["corpus"], condition["language"], condition["winner"]
        cache = output / f"{corpus}_{language}.json"
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved["signature_sha256"] != fingerprint(signature):
                raise ValueError("No coincide la caché del diagnóstico")
            conditions.append(saved)
            continue
        started = time.perf_counter()
        directory = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices") / config["source_experiment"]
        manifest = json.loads((directory / "manifest.json").read_text())
        records = read_split(directory, manifest, "train")
        documents = [r["texts"][language] for r in records]
        print(f"Diagnóstico {corpus}/{language}: señal cruzada sobre {len(documents)} documentos de train", flush=True)
        signal_started = time.perf_counter()
        signal = crossfit_information(documents, [r["group"] for r in records], order=winner["order"], **config["ngram"])
        signal_seconds = time.perf_counter() - signal_started
        original = root / "outputs" / config["source_experiment"] / corpus / language / "tokenizers"
        tokens = old_root / corpus / language / "tokenizers"
        paths = {}
        for name in ("bpe", "information"):
            tokenizer = load_tokenizer(tokens / f"{name}.json")
            print(f"  Reproduciendo trayectoria {name} en {len(settings['checkpoints'])} estados", flush=True)
            paths[name] = inspect_trajectory(tokenizer, documents, signal, settings["checkpoints"], winner["alpha"],
                                             settings["sample_documents"], settings["sample_seed"], verify_information=name == "information")
        indices = paths["bpe"]["sample_document_indices"]
        sampled_docs = [documents[i] for i in indices]
        sampled_scores = [signal.occurrence_scores[i] for i in indices]
        final_metrics = []
        for path in sorted(tokens.glob("*.json")):
            tokenizer = load_tokenizer(path)
            final_metrics.append({"variant": path.stem,
                                  "sample_type": token_information_metrics(tokenizer, sampled_docs, type_means=signal.type_means),
                                  "sample_occurrence": token_information_metrics(tokenizer, sampled_docs, occurrence_scores=sampled_scores)})
        saved = {"signature_sha256": fingerprint(signature), "corpus": corpus, "language": language, "winner": winner,
                 "train_bytes": manifest["splits"]["train"]["bytes"][language], "signal_seconds": signal_seconds,
                 "paths": paths, "trace": _trace_summary(tokens, original, winner), "final_sample_metrics": final_metrics,
                 "seconds": time.perf_counter() - started}
        _write_json(cache, saved)
        conditions.append(saved)
        print(f"  Completado en {saved['seconds']:.1f} s", flush=True)
        del signal
        gc.collect()
    return {"settings": settings, "conditions": conditions, "replication_summary": replication["descriptive"],
            "replication_prepared": replication["prepared"], "code_changes_since_training": replication["code_changes_since_training"],
            "seconds": sum(c["seconds"] for c in conditions)}
