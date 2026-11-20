"""Comprobar entradas y preparar el preflight de #13, sin entrenar modelos.

python scripts/prepare_scale_preflight.py --out-dir outputs/scale_main_preflight_v1
Añadir --probe para codificar prefijos CPU comunes. No abre reservas, no usa
CUDA y nunca lanza las ocho celdas que aparecen como matriz prevista.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from information_guided_bpe.survey import scale_preflight
from information_guided_bpe.survey.scale_run import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/scale_main_preflight_v1.json'))
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--calibration-bundle', action='store_true',
                        help='Preparar prefijos y tokenizadores para trasladar al laboratorio; no usa GPU')
    args = parser.parse_args()
    config_path = ROOT / args.config
    spec = json.loads(config_path.read_text())
    scale_preflight.validate_spec(spec)
    output = ROOT / args.out_dir
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
              'config': spec, 'config_sha256': file_sha256(config_path),
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
              'python': platform.python_version(),
              'code_sha256': {str(p.relative_to(ROOT)): file_sha256(p) for p in
                             [Path(__file__), *sorted((ROOT / 'src/information_guided_bpe').rglob('*.py'))]}}
    path = output / 'preflight.json'
    def save():
        partial = path.with_suffix('.json.part')
        partial.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        partial.replace(path)
    save()
    try:
        print('Verificando snapshot, evidencia y tokenizadores finales', flush=True)
        report['inputs'] = scale_preflight.check_inputs(ROOT, spec)
        report['planning_scenario'] = scale_preflight.planning_scenario(ROOT, spec, report['inputs'])
        if args.probe:
            print('Codificando prefijos CPU comunes a cuatro reglas', flush=True)
            report['encoding_probe'] = scale_preflight.probe_encoding(ROOT, spec, output / 'streams', report['inputs'])
        if args.calibration_bundle:
            bundle = scale_preflight.prepare_calibration_bundle(ROOT, spec, output / 'calibration_bundle', report['inputs'])
            report['calibration_bundle'] = {'path': str((output / 'calibration_bundle').relative_to(ROOT)),
                                            'sha256': file_sha256(output / 'calibration_bundle/calibration_bundle.json'),
                                            'samples': bundle['samples']}
        report['status'] = 'preflight_inputs_verified_principal_blocked'
        report['operational_decisions'] = spec['pending_operational_decisions']
        report['pending'] = {k: v for k, v in spec['pending_operational_decisions'].items()
                             if v is None or v is False}
        save()
        print(json.dumps({'status': report['status'], 'expected_models': len(report['inputs']['matrix']),
                          'artifacts_verified': report['inputs']['artifacts_verified'],
                          'planning_gpu_hours': report['planning_scenario']['gpu_hours_total'],
                          'planning_is_approved_budget': False}, ensure_ascii=False), flush=True)
    except BaseException as error:
        report.update(status='incomplete', error=f'{type(error).__name__}: {error}')
        save()
        raise


if __name__ == '__main__':
    main()
