"""Extraer y analizar pérdidas de desarrollo; no entrena modelos ni abre test.

Ejecutar desde la raíz:
  python scripts/run_category_diagnostics.py --stage all
La configuración fija datos, semillas, controles, categorías, IC y ejemplos.
Los artefactos con texto y registros por token quedan solo en outputs/.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from information_guided_bpe.survey import category_diagnostics as diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/category_diagnostics_v1.json"))
    parser.add_argument("--stage", choices=("freeze", "extract", "analyze", "all"), default="all")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    for stage in (("extract", "analyze") if args.stage == "all" else (args.stage,)):
        result = getattr(diagnostics, stage)(ROOT, config)
        print(json.dumps({"stage": stage, "protocol_sha256": result.get("protocol_sha256", result.get("sha256")),
                          "evaluations": result.get("evaluations"), "comparisons": len(result.get("comparisons", [])),
                          "seconds": result.get("seconds"), "reused": result.get("reused")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
