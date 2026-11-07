"""Medir la diferencia entre pretokenizaciones sin entrenar modelos.

Responde con datos: ¿qué fracción de los tokens son espacios?, ¿cuánto sube
bytes/token con el espacio pegado a la palabra?, ¿el texto trae la puntuación
separada por espacios? Entrena BPE (motor incremental) con cada esquema y mide
sobre desarrollo (o sobre train si no se pasa `--dev`, lo que se registra).

Ejemplo:
  python scripts/compare_pretokenization.py --train data/opus_books/iteration_v2/train.jsonl \
      --dev data/opus_books/iteration_v2/model_dev.jsonl --language en --sizes 512 2048
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import engine, tokenizers
from information_guided_bpe.survey.information import crossfit_information, token_information_metrics
from information_guided_bpe.survey.io import read_documents
from information_guided_bpe.survey.pretokenization import SCHEMES, check_partition, spacing_report, tokenization_report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--language")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=SCHEMES)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--with-information", action="store_true",
                        help="Calcular también el CV de la información (más lento: n-grama en Python)")
    parser.add_argument("--order", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    train, groups = read_documents(args.train, args.language, args.max_documents)
    dev = read_documents(args.dev, args.language, args.max_documents)[0] if args.dev else None
    evaluated = dev if dev is not None else train
    report = {"train_documents": len(train), "evaluation": "desarrollo" if dev is not None else "train (sin desarrollo)",
              "spacing": spacing_report(train), "rows": []}
    print("Espaciado de la puntuación en train:", report["spacing"])
    for scheme in args.schemes:
        check_partition(train[:200], scheme)
        signal = crossfit_information(train, groups, order=args.order, pretokenization=scheme) if args.with_information else None
        largest = max(args.sizes)
        started = time.perf_counter()
        full = engine.train_incremental(train, largest - 256, "bpe", pretokenization=scheme)
        seconds = time.perf_counter() - started
        for size in sorted(args.sizes):
            tokenizer = tokenizers.prefix(full, size)
            row = {"scheme": scheme, "vocabulary_size": size, "build_seconds_largest": seconds,
                   **tokenization_report(tokenizer, evaluated)}
            if signal is not None:
                row["information_cv"] = token_information_metrics(tokenizer, evaluated, model=signal.evaluation_model)["cv"]
            report["rows"].append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print("Guardado:", args.out)


if __name__ == "__main__":
    main()
