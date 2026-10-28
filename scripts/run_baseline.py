"""Ejecutar desde cualquier directorio; parámetros en JSON, sin flags ocultos."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.experiment import run_baseline


def main():
    parser = argparse.ArgumentParser(description="Experimento BPE/información con modelo chico inglés–español")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline_books.json")
    parser.add_argument("--prepare-only", action="store_true", help="Descargar, agrupar y guardar particiones sin entrenar")
    args = parser.parse_args()
    run_baseline(ROOT, json.loads(args.config.read_text(encoding="utf-8")), args.prepare_only)


if __name__ == "__main__":
    main()
