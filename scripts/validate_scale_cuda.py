"""Ejecutar las comprobaciones autocontenidas del notebook 21 y guardar evidencia.

Ejemplo en S004: python scripts/validate_scale_cuda.py --calibrate
Usa solo PyTorch/NumPy y la biblioteca estándar, sin instalar Jupyter remoto.
El código científico y sus comprobaciones permanecen en el notebook; este
script registra salidas, procedencia y observaciones de la ejecución actual.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
TAGS = ("validate_state_identity", "validate_process_resume", "calibrate_xl_cuda")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--calibrate', action='store_true')
    parser.add_argument('--calibration-steps', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.calibration_steps <= 100:
        parser.error('--calibration-steps debe estar entre 1 y 100')
    if args.calibrate and args.device != 'cuda':
        parser.error('La calibración xl requiere --device cuda')
    import numpy as np
    import torch

    if args.device == 'cuda':
        if not torch.cuda.is_available():
            parser.error('CUDA no está disponible')
        status = subprocess.run(
            ['nvidia-smi', '--id=0', '--query-gpu=utilization.gpu,memory.used',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
        utilization, memory = map(int, status.stdout.strip().split(','))
        if utilization > 10 or memory > 1024:
            parser.error(f'GPU ocupada ({utilization}% / {memory} MiB)')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(tempfile.mkdtemp(prefix=f'validacion_{args.device}_{stamp}_',
                                  dir=_output_parent()))
    tempfile.tempdir = str(output)
    # El notebook 21 original es una sección de 07_regimen_principal (unificación del 29/11/2026).
    notebook_path = ROOT / 'notebooks/07_regimen_principal.ipynb'
    original = json.loads(notebook_path.read_text(encoding='utf-8'))
    selected = {}
    for cell in original['cells']:
        for tag in cell.get('metadata', {}).get('tags', []):
            if tag in TAGS:
                if tag in selected:
                    raise ValueError(f'Celda duplicada: {tag}')
                selected[tag] = cell
    if set(selected) != set(TAGS):
        raise ValueError('Faltan comprobaciones etiquetadas del notebook 21')
    receipt = {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
        'hostname': platform.node(), 'python': platform.python_version(),
        'torch': str(torch.__version__), 'numpy': np.__version__,
        'device': args.device, 'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
        'calibration_requested': args.calibrate, 'calibration_steps': args.calibration_steps,
        'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (notebook_path, ROOT / 'src/information_guided_bpe/lm.py', Path(__file__))},
    }
    (output / 'procedencia.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': original['metadata'], 'cells': [
        markdown('# Validación del runner y calibración opcional\n\n'
                 'Ejecución local derivada del notebook 21. Procedencia en `procedencia.json`. '
                 'Se conservan únicamente resultados de infraestructura, sin textos de corpus.')
    ]}
    nb['metadata']['language_info'] = {'name': 'python', 'version': platform.python_version()}
    scope = {'project_root': ROOT, 'validation_device': args.device,
             'run_calibration': args.calibrate, 'calibration_steps': args.calibration_steps}
    observations = []
    failed = False
    for index, tag in enumerate(TAGS, 1):
        print(f'Iniciando {tag}...', flush=True)
        source = ''.join(selected[tag]['source'])
        captured = io.StringIO()
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                exec(compile(source, tag, 'exec'), scope)
            observation = scope['observacion']
        except Exception:
            failed = True
            traceback.print_exc(file=captured)
            observation = 'Esta celda falló. La salida no verifica su criterio; revisar el error.'
        text = captured.getvalue()
        print(text, end='', flush=True)
        print(f'Duración de la celda: {time.perf_counter() - start:.2f} s', flush=True)
        nb['cells'].extend([
            {'cell_type': 'code', 'metadata': {'tags': [tag]}, 'source': source.splitlines(True),
             'execution_count': index, 'outputs': [
                 {'output_type': 'stream', 'name': 'stdout', 'text': text.splitlines(True)}]},
            markdown('**Observaciones.** ' + observation),
        ])
        observations.append(observation)
        _save_notebook(output, nb)
        if failed:
            break
    nb['cells'].append(markdown('## Observación general\n\n' + '\n\n'.join(observations)
        + '\n\nPendientes: protocolo/datos del régimen principal e igual cómputo. '
          'No se entrenó la matriz experimental ni se abrió test.'))
    _save_notebook(output, nb)
    print('Evidencia guardada:', output, flush=True)
    return int(failed)


def _output_parent() -> Path:
    parent = ROOT / 'outputs'
    parent.mkdir(exist_ok=True)
    return parent


def markdown(text: str) -> dict:
    return {'cell_type': 'markdown', 'metadata': {}, 'source': [text + '\n']}


def _save_notebook(output: Path, nb: dict) -> None:
    # IDs estables dentro de esta ejecución, válidos para nbformat 4.5.
    for index, cell in enumerate(nb['cells']):
        cell.setdefault('id', f'validation-{index}')
    (output / 'validacion.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
