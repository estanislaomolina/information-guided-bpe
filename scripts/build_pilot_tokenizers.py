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
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import engine, tokenizers
from information_guided_bpe.survey.cohesion import crossfit_cohesion
from information_guided_bpe.survey.information import crossfit_information, token_information_metrics
from information_guided_bpe.survey.io import read_documents, read_documents_prefix
from information_guided_bpe.survey.pretokenization import SCHEMES, tokenization_report
from information_guided_bpe.survey.scale_run import file_sha256, take_bytes


def main():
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
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.train_max_bytes is not None and args.max_documents is None and args.train.suffix == ".jsonl":
        # Train de varios GiB: se leen solo los documentos del prefijo pedido.
        if args.language is None:
            parser.error("Con jsonl indicar --language")
        train, groups, _ = read_documents_prefix(args.train, args.language, args.train_max_bytes)
    else:
        train, groups = read_documents(args.train, args.language, args.max_documents)
        if args.train_max_bytes is not None:
            train, groups, _ = take_bytes(train, groups, args.train_max_bytes)
    dev = read_documents(args.dev, args.language, args.max_documents)[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scheme, largest = args.pretokenization, max(args.sizes)
    if min(args.sizes) < 256:
        parser.error("Los vocabularios deben incluir los 256 bytes")
    provenance = {"train_sha256": file_sha256(args.train),
                  "dev_sha256": file_sha256(args.dev),
                  "train_max_bytes": args.train_max_bytes, "max_documents": args.max_documents,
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
    signal = crossfit_information(train, groups, order=args.order, pretokenization=scheme)
    cohesion = crossfit_cohesion(train, groups, order=args.order, pretokenization=scheme) if "cohesion" in args.rules else None
    signal_seconds = time.perf_counter() - signal_started
    # La sorpresa de desarrollo es común: no volver a puntuar cada byte para
    # cada regla y vocabulario. Se conserva la medición por ocurrencia.
    dev_scores = [signal.evaluation_model.surprise(text) for text in dev]
    rows = []
    skipped = []
    jobs = [(rule, seed) for rule in args.rules for seed in (args.random_seeds if rule == "random" else [17])]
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
        for size in sorted(args.sizes):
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
                                                          "build_seconds_largest": seconds})
            if any(tokenizer.decode(tokenizer.encode(text)) != text for text in dev):
                raise AssertionError("El tokenizador no reconstruye un documento de desarrollo")
            admissible = [step["admissible"] for step in tokenizer.trace if "admissible" in step]
            row = {"rule": name, "vocabulary_size": size, "pretokenization": scheme, "build_seconds_largest": seconds,
                   **tokenization_report(tokenizer, dev),
                   "information_cv": token_information_metrics(tokenizer, dev, occurrence_scores=dev_scores)["cv"],
                   "median_admissible": statistics.median(admissible) if admissible else None,
                   "steps_with_single_candidate": sum(a == 1 for a in admissible) if admissible else None,
                   "file": str(path), "reversible_documents": len(dev)}
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "file"}, flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(
        {"alpha": args.alpha, "order": args.order, "pretokenization": scheme, "train_documents": len(train),
         "train_bytes": sum(len(t.encode('utf-8')) for t in train), "signal_seconds": signal_seconds,
         "provenance": provenance, "input_signature": signature, "skipped": skipped,
         "dev_documents": len(dev), "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Resumen:", args.out_dir / "summary.json")


if __name__ == "__main__":
    main()
