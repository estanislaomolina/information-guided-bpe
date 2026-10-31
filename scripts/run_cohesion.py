"""Preparar o entrenar la ablación de cohesión del notebook 10."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.cohesion_experiment import run_cohesion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cohesion_v1.json")
    parser.add_argument("--stage", choices=("prepare", "train"), default="prepare")
    parser.add_argument("--corpus", choices=("Books", "GlobalVoices"))
    parser.add_argument("--language", choices=("en", "es"))
    args = parser.parse_args()
    result = run_cohesion(ROOT, json.loads(args.config.read_text()), stage=args.stage, corpus=args.corpus, language=args.language)
    print(f"Estado: {result['status']}; modelos nuevos completos: {result['completed']}/{result['expected']}")


if __name__ == "__main__":
    main()
