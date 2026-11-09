"""¿Alcanza este corpus? Mide su tamaño y hasta qué vocabulario sostiene fusiones frecuentes.

Para decidir el corpus de la etapa de escala sin adivinar:
1. cuántos bytes, documentos, tipos y tokens tiene (o lee los bytes de un manifiesto);
2. hasta qué tamaño de vocabulario la mejor fusión todavía aparece al menos t veces (si a
   16K la mejor fusión aparece 3 veces, ese corpus no sostiene 16K y 32K sería ruido);
3. bytes por token a distintos vocabularios (insumo de `configs/scale_v1.json`);
4. qué modelos de la escalera tienen datos suficientes con ese corpus.

Ejemplos:
  python scripts/corpus_budget.py --train data/opus_books/iteration_v2/train.jsonl --language en
  python scripts/corpus_budget.py --manifest data/opus_books/iteration_v2/manifest.json
  python scripts/corpus_budget.py --train corpus/ --max-merges 32000 --pretokenization gpt2
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import engine, scale, tokenizers
from information_guided_bpe.survey.io import read_documents
from information_guided_bpe.survey.pretokenization import SCHEMES, pretokenize, tokenization_report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--language")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--pretokenization", default="whitespace", choices=SCHEMES)
    parser.add_argument("--max-merges", type=int, default=2000)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--tokens-per-param", type=float, default=20.0)
    args = parser.parse_args()
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        print(f"Manifiesto {args.manifest} (corpus {manifest.get('corpus')})")
        for split, info in manifest["splits"].items():
            print(f"  {split:13s} bytes {info.get('bytes')}  fragmentos {info.get('fragments')}  grupos {len(info.get('groups', []))}")
    if not args.train:
        return
    documents, _ = read_documents(args.train, args.language, args.max_documents)
    total = sum(len(d.encode("utf-8")) for d in documents)
    types = len({p for d in documents for p in pretokenize(d, args.pretokenization)})
    print(f"\nCorpus {args.train}: {len(documents)} documentos, {total:,} bytes ({total / 2**20:.2f} MiB), {types:,} tipos ({args.pretokenization})")
    merges = args.max_merges
    tokenizer = engine.train_incremental(documents, merges, "bpe_a", pretokenization=args.pretokenization)
    print(f"\nBPE-A entrenado hasta {256 + len(tokenizer.steps)} piezas. Vocabulario hasta el que la mejor fusión aparece >= t veces:")
    for row in scale.saturation(tokenizer):
        state = "se agota" if row["exhausted"] else f"no se agota hasta {256 + len(tokenizer.steps)}"
        print(f"  t={row['min_occurrences']:>3d}: vocabulario {row['vocabulary_size']:>6d} ({state})")
    sizes = [s for s in (512, 2048, 8192, 16384, 32768) if s <= 256 + len(tokenizer.steps)]
    measured = {}
    print("\nBytes por token (sobre este mismo corpus):")
    for size in sizes:
        measured[size] = tokenization_report(tokenizers.prefix(tokenizer, size), documents)["bytes_per_token"]
        print(f"  vocabulario {size:>6d}: {measured[size]:.3f}")
    print(f"\nModelos con datos suficientes a {args.tokens_per_param:g} tokens por parámetro no embebido (1 época):")
    for name, model in scale.MODEL_LADDER.items():
        for size in sorted({*sizes[:1], *sizes[-1:]}):
            counts = scale.parameter_counts(model, size)
            needed = args.tokens_per_param * counts["non_embedding"] * measured[size]
            print(f"  {name:3s} vocabulario {size:>6d}: necesita {needed / 2**20:>10.1f} MiB -> {'alcanza' if needed <= total else 'NO alcanza'}")


if __name__ == "__main__":
    main()
