"""Ejecutar la iteración de selección y reserva sin parámetros implícitos."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.iteration import run_iteration


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Desarrollo de BPE-información y reserva independiente")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/iteration_v2.json")
    parser.add_argument("--stage", choices=["prepare", "development", "all"], default="all")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_iteration(ROOT, json.loads(args.config.read_text()), args.stage, args.workers)
