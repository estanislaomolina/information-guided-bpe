"""Ejecutar por etapas la estabilidad del piloto del notebook 11."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.stability import run_stability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stability_v1.json")
    parser.add_argument("--stage", choices=("prepare", "evaluate_existing", "train", "evaluate"), default="prepare")
    parser.add_argument("--corpus", choices=("Books", "GlobalVoices"))
    parser.add_argument("--language", choices=("en", "es"))
    args = parser.parse_args()
    r = run_stability(ROOT, json.loads(args.config.read_text()), stage=args.stage, corpus=args.corpus, language=args.language)
    print(f"Modelos nuevos: {r['new_completed']}/{r['new_expected']}; evaluados: {r['evaluated']}/{r['evaluation_expected']}")


if __name__ == "__main__":
    main()
