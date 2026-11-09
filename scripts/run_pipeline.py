"""Runner único del pipeline de resultados.

Etapas (en este orden con `--stage all`, que no entrena):
  ingest   resultados existentes -> archivo tidy (una fila por modelo x split x grupo x métrica)
  ledger   registro de particiones quemadas (qué grupos ya se usaron y para qué)
  analyze  tablas T1-T5 con intervalos de confianza y tabla de diseño (efecto mínimo detectable)
  plan     dimensionamiento del barrido de escala (parámetros, datos, FLOPs, horas)
  train    ejecuta celdas del barrido (--backend torch|dry); no forma parte de `all`

Ejemplos:
  python scripts/run_pipeline.py --stage all
  python scripts/run_pipeline.py --stage train --backend dry --limit 4      # prueba del circuito
  python scripts/run_pipeline.py --stage train --backend torch --grid diagonal --limit 1

`--root` cambia la raíz del proyecto (por defecto, la de este repositorio): sirve para
probar sobre un árbol sintético (`survey.dryrun.write_synthetic_project`) sin tocar `outputs/`.
Solo lee los resultados existentes; escribe tidy, tablas, registro y plan.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import pipeline

STAGES = ("ingest", "ledger", "analyze", "plan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline_v1.json"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=(*STAGES, "train", "all"), default="all")
    parser.add_argument("--backend", choices=("torch", "dry"), default="torch")
    parser.add_argument("--grid")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / args.config).read_text(encoding="utf-8"))
    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "train":
            summary = pipeline.stage_train(root, config, backend=args.backend, grid=args.grid, limit=args.limit)
        else:
            summary = getattr(pipeline, f"stage_{stage}")(root, config)
        table = summary.pop("table", None)
        print(f"[{stage}]", json.dumps(summary, ensure_ascii=False, default=str))
        if table:
            for row in table:
                print("   ", row)


if __name__ == "__main__":
    main()
