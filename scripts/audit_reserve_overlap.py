"""Cruce de copias entre fuentes reservadas y el corpus preparado (#31). No calcula pérdidas.

Lee los textos de las reservas SOLO para firmarlos (apertura limitada) y escribe conteos,
identificadores y hashes. Requiere declarar quién autorizó la apertura. No descarga nada:
las reservas deben estar ya en disco (`.jsonl`, `.jsonl.gz` o prefijo `.gz.prefix`).

Ejemplo:
python scripts/audit_reserve_overlap.py \
    --prepared data/dolma_scale_main_v1/dolma_scale_main_v1 \
    --reserve wiki=data/reservas/wiki.jsonl.gz --reserve pes2o=data/reservas/pes2o.jsonl.gz \
    --output outputs/reserve_overlap_main_v1 \
    --authorized-by "Nombre Apellido, 2026-11-20 (acta de la reunión)"

Para una prueba rápida sin indexar todo train: ver `--splits`; train es obligatorio porque
es donde se busca. El índice es reanudable: si se corta, repetir el mismo comando.
Ver docs/protocolo-escala-principal.md §9 para decidir qué hacer con los resultados.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from information_guided_bpe.survey import reserve_overlap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True, help="carpeta con manifest.json y los splits")
    parser.add_argument("--reserve", action="append", required=True, metavar="NOMBRE=RUTA",
                        help="fuente reservada del manifiesto y su archivo; repetible")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorized-by", required=True, help="quién y cuándo autorizó la apertura limitada")
    parser.add_argument("--splits", nargs="+", default=["train", "signal_dev", "model_dev"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1, help="Firmas CPU en paralelo; SQLite conserva orden y checkpoints")
    parser.add_argument("--limit-bytes", type=int, default=None, help="tope de descompresión por prefijo")
    parser.add_argument("--min-bytes", type=int, default=0, help="ignorar documentos de reserva más cortos")
    args = parser.parse_args()
    reserves = {}
    for item in args.reserve:
        name, separator, path = item.partition("=")
        if not separator or not name or not path:
            parser.error(f"--reserve espera NOMBRE=RUTA, recibió {item!r}")
        reserves[name] = Path(path)
    report = reserve_overlap.audit_reserves(args.prepared, reserves, args.output, authorization=args.authorized_by,
                                            splits=tuple(args.splits), limit_bytes=args.limit_bytes,
                                            batch_size=args.batch_size, min_bytes=args.min_bytes, workers=args.workers)
    print(json.dumps({"splits_indexed": report["splits_indexed"], "seconds": report["seconds"],
                      "sources": {k: {x: v[x] for x in ("documents_audited", "exact_hits", "near_hits", "host_hits",
                                                        "documents_with_any_hit", "hit_rate")}
                                  for k, v in report["sources"].items()}}, indent=2))
    print(f"Informe: {args.output / 'reserve_overlap_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
