"""Ejecutar el protocolo registrado de #30 sobre un snapshot local auditado.

Desde la raíz: python scripts/select_main_tokenizers.py --snapshot-root
data/dolma_scale_main_v1 --out-dir outputs/tokenizers_main_selection_v1

Después, construir los vocabularios con el mismo recibo: añadir --stage build
--max-seconds 3600. Ese presupuesto es explícito y separado de la selección.
No descarga datos, no cambia la configuración registrada y no usa GPU.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from information_guided_bpe.survey.tokenizer_selection import run_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/tokenizers_main_v1.json'))
    parser.add_argument('--snapshot-root', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=('select', 'build'), default='select')
    parser.add_argument('--max-seconds', type=float, help='Presupuesto separado obligatorio para build')
    args = parser.parse_args()
    if args.stage == 'select' and args.max_seconds is not None:
        parser.error('La selección usa el presupuesto registrado en configuración')
    config = json.loads((ROOT / args.config).read_text())
    result = run_selection(ROOT, config, ROOT / args.out_dir, snapshot_root=ROOT / args.snapshot_root,
                           final=args.stage == 'build', final_seconds=args.max_seconds)
    print(json.dumps({k: result[k] for k in ('status', 'selected_order', 'selected_alpha')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
