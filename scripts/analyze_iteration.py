"""Exportar el análisis y auditar la aproximación sin reevaluar la reserva."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.iteration_analysis import audit_segmentations, audit_selected_types, collect_iteration


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analizar métricas persistidas de una iteración completada")
    parser.add_argument("--experiment", default="iteration_v2")
    args = parser.parse_args()
    report = collect_iteration(ROOT, args.experiment)
    if not report["complete"]:
        raise SystemExit("La iteración no terminó; no se exportan conclusiones finales")
    report["type_audit"] = audit_selected_types(ROOT, args.experiment)
    report["segmentation_audit"] = audit_segmentations(ROOT, args.experiment)
    path = ROOT / "outputs" / args.experiment / "analysis.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print("Análisis exportado:", path)
