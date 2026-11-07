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
from information_guided_bpe.survey.io import read_documents
from information_guided_bpe.survey.pretokenization import SCHEMES, tokenization_report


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
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    train, groups = read_documents(args.train, args.language, args.max_documents)
    dev = read_documents(args.dev, args.language, args.max_documents)[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scheme, largest = args.pretokenization, max(args.sizes)
    # La señal sirve a la regla de información y su modelo de evaluación mide el CV de todas.
    signal = crossfit_information(train, groups, order=args.order, pretokenization=scheme)
    cohesion = crossfit_cohesion(train, groups, order=args.order, pretokenization=scheme) if "cohesion" in args.rules else None
    rows = []
    jobs = [(rule, seed) for rule in args.rules for seed in (args.random_seeds if rule == "random" else [17])]
    for rule, seed in jobs:
        name = f"random_s{seed}" if rule == "random" else rule
        started = time.perf_counter()
        full = engine.train_incremental(train, largest - 256, rule, alpha=args.alpha, seed=seed,
                                        type_means=signal.type_means, pretokenization=scheme,
                                        groups=groups, cohesion_signal=cohesion)
        seconds = time.perf_counter() - started
        for size in sorted(args.sizes):
            tokenizer = tokenizers.prefix(full, size)
            path = args.out_dir / f"{name}_{size}.json"
            tokenizers.save_tokenizer(path, tokenizer, {"alpha": args.alpha, "order": args.order, "random_seed": seed})
            admissible = [step["admissible"] for step in tokenizer.trace if "admissible" in step]
            row = {"rule": name, "vocabulary_size": size, "pretokenization": scheme, "build_seconds_largest": seconds,
                   **tokenization_report(tokenizer, dev),
                   "information_cv": token_information_metrics(tokenizer, dev, model=signal.evaluation_model)["cv"],
                   "median_admissible": statistics.median(admissible) if admissible else None,
                   "steps_with_single_candidate": sum(a == 1 for a in admissible) if admissible else None,
                   "file": str(path)}
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "file"}, flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(
        {"alpha": args.alpha, "order": args.order, "pretokenization": scheme, "train_documents": len(train),
         "dev_documents": len(dev), "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Resumen:", args.out_dir / "summary.json")


if __name__ == "__main__":
    main()
