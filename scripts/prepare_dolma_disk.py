"""Preparar/auditar prefijos LOCALES de Dolma con SQLite; no descarga nada.

Ejemplo con insumos del piloto ya disponibles, en otra salida:
python scripts/prepare_dolma_disk.py --config configs/dolma_scale_pilot_v1.json \
    --raw-root data/dolma_scale_pilot_v1/raw --output-root data/dolma_disk_local
python scripts/prepare_dolma_disk.py --stage audit --output-root data/dolma_disk_local
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from information_guided_bpe.survey import dolma_disk


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'audit'), default='prepare')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--raw-root', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--cache-mib', type=int, default=32)
    parser.add_argument('--max-record-bytes', type=int, default=16 << 20)
    parser.add_argument('--max-seconds', type=float)
    args = parser.parse_args()
    if min(args.batch_size, args.cache_mib, args.max_record_bytes) < 1:
        parser.error('Límites operativos positivos')
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error('--max-seconds debe ser positivo')
    if args.stage == 'audit':
        result = dolma_disk.audit(ROOT / args.output_root, cache_mib=args.cache_mib)
    else:
        if args.config is None:
            parser.error('--config es obligatorio para preparar')
        config = json.loads((ROOT / args.config).read_text(encoding='utf-8'))
        config['root'] = str(args.output_root)
        started = time.perf_counter()
        stop = (lambda stage, count: time.perf_counter() - started >= args.max_seconds) if args.max_seconds else None
        try:
            manifest = dolma_disk.prepare(ROOT, config,
                raw_root=ROOT / args.raw_root if args.raw_root is not None else None,
                batch_size=args.batch_size, cache_mib=args.cache_mib,
                max_record_bytes=args.max_record_bytes, should_stop=stop)
        except dolma_disk.PreparationInterrupted as error:
            print(json.dumps({'stage': args.stage, 'interrupted': str(error),
                              'next': 'Repetir el comando para continuar; ingesta por fuente, agrupación por batch.'},
                             ensure_ascii=False), flush=True)
            return 75
        result = {'format': manifest['format'], 'diagnostics': manifest['diagnostics'],
                  'workspace_bytes': manifest['workspace_bytes'],
                  'splits': {s: {'bytes': e['bytes'], 'documents': e['fragments'], 'groups': e['group_count']}
                             for s, e in manifest['splits'].items()}}
    print(json.dumps({'stage': args.stage, **result}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
