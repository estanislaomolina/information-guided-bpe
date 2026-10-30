"""Preparar o entrenar el diagnóstico de desarrollo del notebook 08."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.replication import run_replication


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/replication_v3.json")
    parser.add_argument("--stage", choices=("prepare", "train"), default="prepare")
    parser.add_argument("--corpus", choices=("Books", "GlobalVoices"))
    parser.add_argument("--language", choices=("en", "es"))
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    result = run_replication(ROOT, settings, stage=args.stage, corpus=args.corpus, language=args.language)
    print(f"Estado: {result['status']}; modelos completos: {result['completed']}/{result['expected']}")


if __name__ == "__main__":
    main()
