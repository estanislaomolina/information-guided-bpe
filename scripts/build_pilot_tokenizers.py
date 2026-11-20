"""Construir los tokenizadores del piloto (sin entrenar modelos) y medirlos.

Construye las reglas pedidas a los tamaños indicados (por defecto 16K y 32K) y
guarda cada tokenizador y un resumen con bytes/token, CV de la información por
token (hipótesis 1), pasos con candidato único y tiempo. Se entrena una vez el
tamaño mayor y se cortan los menores (cada regla decide un paso solo con el
estado anterior, así que el prefijo coincide con entrenar por separado).

Ejemplo:
  python scripts/build_pilot_tokenizers.py --train data/.../train.jsonl --dev data/.../signal_dev.jsonl \
      --language en --pretokenization gpt2 --out-dir outputs/pilot_tokenizers
Dispersión usa los grupos del jsonl (autor, mes, familia de copias); con otro
formato de entrada es un grupo por documento, costoso en corpus grandes.
Para el corpus principal, --corpus-manifest comprueba las identidades de
train/signal_dev y --dev-max-bytes acota la evaluación intrínseca. El recibo
separa las exposiciones y nunca registra entrenamiento neuronal como ejecutado.
"""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import resource
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import engine, tokenizers
from information_guided_bpe.survey.cohesion import crossfit_cohesion
from information_guided_bpe.survey.information import crossfit_information, token_information_metrics
from information_guided_bpe.survey.io import document_exposure, read_documents, read_documents_prefix
from information_guided_bpe.survey.pretokenization import SCHEMES, tokenization_report
from information_guided_bpe.survey.scale_run import file_sha256, take_bytes


def main():
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--language")
    parser.add_argument("--sizes", type=int, nargs="+", default=[16384, 32768])
    parser.add_argument("--rules", nargs="+", default=list(engine.RULES), choices=engine.RULES)
    parser.add_argument("--pretokenization", default="whitespace", choices=SCHEMES)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument("--order", type=int, default=7)
    parser.add_argument("--random-seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--train-max-bytes", type=int, help="Prefijo de documentos completos común a todas las reglas")
    parser.add_argument("--dev-max-bytes", type=int, help="Acotar también las sorpresas de desarrollo en RAM")
    parser.add_argument("--signal-seed", type=int, default=17, help="Semilla de los dos pliegues agrupados")
    parser.add_argument("--signal-only", action="store_true", help="Medir NLL por byte sin construir vocabularios; selección de orden")
    parser.add_argument("--corpus-manifest", type=Path, help="Verificar train/signal_dev contra dolma_disk_manifest_v1; no abre reservas")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if (min(args.sizes) < 256 or args.order < 1 or not 0 < args.alpha <= 1
            or any(value is not None and value < 1 for value in
                   (args.max_documents, args.train_max_bytes, args.dev_max_bytes))):
        parser.error("Vocabularios >=256; orden, límites y alpha positivos (alpha <=1)")
    if args.max_documents is not None and (args.train_max_bytes or args.dev_max_bytes):
        parser.error("Elegir límites por bytes o max-documents, sin combinarlos")
    train_sha, dev_sha = file_sha256(args.train), file_sha256(args.dev)
    manifest = None
    if args.corpus_manifest is not None:
        manifest = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))
        if manifest.get("format") != "dolma_disk_manifest_v1":
            raise ValueError("Formato de manifiesto incompatible")
        for split, observed in (("train", train_sha), ("signal_dev", dev_sha)):
            if manifest["splits"][split]["sha256"] != observed:
                raise ValueError(f"Hash incompatible para {split}; no usar otro split como desarrollo de selección")

    if args.train_max_bytes is not None and args.max_documents is None and args.train.suffix == ".jsonl":
        # Train de varios GiB: se leen solo los documentos del prefijo pedido.
        if args.language is None:
            parser.error("Con jsonl indicar --language")
        train, groups, _ = read_documents_prefix(args.train, args.language, args.train_max_bytes)
    else:
        train, groups = read_documents(args.train, args.language, args.max_documents)
        if args.train_max_bytes is not None:
            train, groups, _ = take_bytes(train, groups, args.train_max_bytes)
    if args.dev_max_bytes is not None:
        if args.language is None:
            parser.error("Con dev-max-bytes indicar --language y un JSONL")
        dev, dev_groups, _ = read_documents_prefix(args.dev, args.language, args.dev_max_bytes)
    else:
        dev, dev_groups = read_documents(args.dev, args.language, args.max_documents)
    train_exposure = document_exposure(train, groups)
    dev_exposure = document_exposure(dev, dev_groups)
    if manifest is not None and set(groups).intersection(dev_groups):
        raise ValueError("Grupos compartidos entre las muestras de train y signal_dev")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scheme, largest = args.pretokenization, max(args.sizes)
    # Una muestra tiene identidad distinta de su archivo completo. También
    # se identifica el código para no reutilizar cachés de otra implementación.
    code_paths = [Path(__file__).resolve(), ROOT / "src/information_guided_bpe/information.py",
                  ROOT / "src/information_guided_bpe/incremental.py",
                  ROOT / "src/information_guided_bpe/bpe.py"]
    code_paths += sorted((ROOT / "src/information_guided_bpe/survey").glob("*.py"))
    code_sha256 = {str(path.relative_to(ROOT)): file_sha256(path) for path in code_paths}
    provenance = {"receipt_format": "tokenizer_exposure_v1", "train_sha256": train_sha,
                  "signal_only": args.signal_only,
                  "dev_sha256": dev_sha,
                  "train_max_bytes": args.train_max_bytes, "max_documents": args.max_documents,
                  "dev_max_bytes": args.dev_max_bytes, "signal_seed": args.signal_seed,
                  "train_selection": train_exposure, "dev_selection": dev_exposure,
                  "code_sha256": code_sha256,
                  "manifest_sha256": file_sha256(args.corpus_manifest) if manifest is not None else None,
                  "pretokenization": scheme, "alpha": args.alpha, "order": args.order,
                  "language": args.language}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    previous_path = args.out_dir / "summary.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    if previous and previous.get("input_signature") != signature:
        raise ValueError("Resumen existente incompatible: usar otro out-dir")
    print("Preparando señal sobre", sum(len(t.encode('utf-8')) for t in train), "bytes de train", flush=True)
    signal_started = time.perf_counter()
    # La señal sirve a la regla de información y su modelo de evaluación mide el CV de todas.
    signal = crossfit_information(train, groups, order=args.order, seed=args.signal_seed, pretokenization=scheme)
    cohesion = crossfit_cohesion(train, groups, order=args.order, pretokenization=scheme) if "cohesion" in args.rules else None
    signal_seconds = time.perf_counter() - signal_started
    # La sorpresa de desarrollo es común: no volver a puntuar cada byte para
    # cada regla y vocabulario. Se conserva la medición por ocurrencia.
    scoring_started = time.perf_counter()
    dev_scores = [signal.evaluation_model.surprise(text) for text in dev]
    dev_signal_bits = math.fsum(math.fsum(values) for values in dev_scores)
    scoring_seconds = time.perf_counter() - scoring_started
    # Cada pliegue ajusta un modelo y puntúa el opuesto. El modelo de
    # evaluación se ajusta aparte con todo el mismo prefijo; nunca con dev.
    exposure = {
        "tokenizer_fit": train_exposure,
        "signal_crossfit": {"selection": train_exposure,
                            "fold_bytes": signal.metadata["fold_bytes"],
                            "fold_documents": signal.metadata["fold_documents"],
                            "fold_groups": [len(gs) for gs in signal.metadata["fold_groups"]],
                            "seed": args.signal_seed, "order": args.order,
                            "mass": signal.metadata["mass"],
                            "unigram_smoothing": signal.metadata["unigram_smoothing"]},
        "signal_evaluation_fit": train_exposure,
        "intrinsic_evaluation": dev_exposure,
        "transformer": {"status": "not_executed", "source_train_sha256": train_sha,
                        "executed_text_bytes": 0,
                        "available_unique_text_bytes": manifest["splits"]["train"]["bytes"][args.language]
                        if manifest is not None else None},
        "scope": "Las huellas verifican identidad; no certifican deduplicación ni independencia de reservas.",
    }
    rows = []
    skipped = []
    jobs = [] if args.signal_only else [(rule, seed) for rule in args.rules for seed in (args.random_seeds if rule == "random" else [17])]
    for rule, seed in jobs:
        name = f"random_s{seed}" if rule == "random" else rule
        started = time.perf_counter()
        cached = args.out_dir / f"{name}_{largest}.json"
        if cached.exists():
            saved = json.loads(cached.read_text())
            if saved.get("metadata", {}).get("input_signature") != signature:
                raise ValueError("Tokenizador existente incompatible: usar otro out-dir")
            full = tokenizers.SurveyBPE.from_json(saved)
            # Recuperar el costo medido: cargar un JSON no es construir BPE.
            seconds = next((r["build_seconds_largest"] for r in previous.get("rows", [])
                            if r["rule"] == name and r["vocabulary_size"] == largest),
                           saved.get("metadata", {}).get("build_seconds_largest"))
        else:
            full = engine.train_incremental(train, largest - 256, rule, alpha=args.alpha, seed=seed,
                                            type_means=signal.type_means, pretokenization=scheme,
                                            groups=groups, cohesion_signal=cohesion)
            seconds = time.perf_counter() - started
        for size in sorted(set(args.sizes)):
            evaluation_started = time.perf_counter()
            if size > len(full.vocabulary):
                skipped.append({"rule": name, "requested": size, "available": len(full.vocabulary)})
                continue
            tokenizer = tokenizers.prefix(full, size)
            path = args.out_dir / f"{name}_{size}.json"
            if path.exists():
                existing = json.loads(path.read_text())
                if (existing.get("metadata", {}).get("input_signature") != signature
                        or tokenizers.SurveyBPE.from_json(existing).to_json() != tokenizer.to_json()):
                    raise ValueError("Tokenizador existente incompatible: usar otro out-dir")
            else:
                tokenizers.save_tokenizer(path, tokenizer, {"alpha": args.alpha, "order": args.order,
                                                          "random_seed": seed, "input_signature": signature,
                                                          "provenance": provenance,
                                                          "build_seconds_largest": seconds,
                                                          "exposure": exposure})
            if any(tokenizer.decode(tokenizer.encode(text)) != text for text in dev):
                raise AssertionError("El tokenizador no reconstruye un documento de desarrollo")
            admissible = [step["admissible"] for step in tokenizer.trace if "admissible" in step]
            row = {"rule": name, "vocabulary_size": size, "pretokenization": scheme, "build_seconds_largest": seconds,
                   **tokenization_report(tokenizer, dev),
                   "information_cv": token_information_metrics(tokenizer, dev, occurrence_scores=dev_scores)["cv"],
                   "median_admissible": statistics.median(admissible) if admissible else None,
                   "steps_with_single_candidate": sum(a == 1 for a in admissible) if admissible else None,
                   "file": str(path), "reversible_documents": len(dev)}
            row["tokenizer_sha256"] = file_sha256(path)
            row["intrinsic_evaluation_seconds"] = time.perf_counter() - evaluation_started
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "file"}, flush=True)
    # En Linux ru_maxrss puede heredar el máximo anterior a exec del padre
    # (por ejemplo Jupyter). VmHWM pertenece a la imagen actual del proceso.
    rusage_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
    peak, peak_source = rusage_peak, "ru_maxrss"
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                peak, peak_source = int(line.split()[1]) * 1024, "proc_VmHWM"
                break
    (args.out_dir / "summary.json").write_text(json.dumps(
        {"alpha": args.alpha, "order": args.order, "pretokenization": scheme, "train_documents": len(train),
         "train_bytes": sum(len(t.encode('utf-8')) for t in train), "signal_seconds": signal_seconds,
         "provenance": provenance, "input_signature": signature, "skipped": skipped,
         "exposure": exposure,
         "signal_only": args.signal_only,
         "signal_dev_bits": dev_signal_bits,
         "signal_dev_nll_bits_per_byte": dev_signal_bits / dev_exposure["text_bytes"],
         "dev_scoring_seconds": scoring_seconds, "invocation_seconds": time.perf_counter() - run_started,
         "environment": {"python": platform.python_version(), "platform": platform.platform()},
         "process_peak_rss_bytes": peak, "process_peak_rss_source": peak_source,
         "ru_maxrss_bytes": rusage_peak,
         "memory_scope": "Máximo residente del proceso completo; no es una medición aislada por regla.",
         "dev_documents": len(dev), "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Resumen:", args.out_dir / "summary.json")


if __name__ == "__main__":
    main()
