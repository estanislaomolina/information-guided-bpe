"""Ejecutar las comprobaciones del notebook 23 en CUDA (o CPU) sin Jupyter.

python -u scripts/validate_compute_comparison.py
Guarda evidencia local; usa modelos de juguete y no abre datos de evaluación final.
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
import tempfile
import time
import traceback

from validate_scale_cuda import ROOT, markdown, _save_notebook


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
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
    # El notebook 23 original es una sección de 02_medicion_e_inferencia (unificación del 29/11/2026).
    source_path = ROOT / 'notebooks/02_medicion_e_inferencia.ipynb'
    original = json.loads(source_path.read_text(encoding='utf-8'))
    cells = [c for c in original['cells'] if c['cell_type'] == 'code'
             and c.get('metadata', {}).get('origen') == '23_comparacion_igual_computo.ipynb']
    observations = [
        'Se construyó la matriz de ocho celdas de juguete. Sus etiquetas no verifican '
        'los selectores reales ni fijan la política experimental o su margen.',
        'La cuenta de posiciones coincidió con las ventanas reales. Pasó la auditoría '
        'de ocho corridas y dos controles; BPE/información conservaron pesos y métricas '
        'finales al desactivar la opción. El corte usa resolución de batch y declara su exceso.',
        'Los cortes antes/en el evento reanudaron con modelos y pérdidas idénticos a '
        'la corrida directa, sin reescribir el recibo ya registrado. La reevaluación '
        'del checkpoint del corte produjo registros idénticos en el mismo dispositivo. '
        'Se reconstruyeron modelos en un mismo proceso, sin simular corte eléctrico.',
        'Los tres casos no alcanzados se declararon sin extrapolar ni construir un '
        'intervalo con semillas elegidas. Las políticas inválidas y el margen excedido '
        'se rechazaron antes de producir modelos.',
        'Se detectaron objetivo alterado, checkpoint ausente/corrupto y paso incompatible '
        'incluso rehasheando el recibo. Tras restaurar archivos pasó la auditoría.',
        'Se reprodujo la referencia de planificación de 7,24 GiB; no es un presupuesto '
        'aprobado, una descarga ni una estimación de horas de GPU.',
    ]
    if len(cells) != len(observations):
        raise ValueError('Cambió la estructura del notebook 23: revisar el ejecutor')
    parent = ROOT / 'outputs'
    parent.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = parent / f'validacion_computo_{args.device}_{stamp}'
    output = Path(tempfile.mkdtemp(prefix=output.name + '_', dir=parent))
    sources = [source_path, ROOT / 'scripts/validate_compute_comparison.py',
               ROOT / 'scripts/validate_scale_cuda.py']
    sources += [ROOT / 'src/information_guided_bpe' / name for name in
                ('lm.py', 'survey/scale_run.py', 'survey/scale_audit.py', 'survey/scale.py',
                 'survey/tokenizers.py', 'survey/token_losses.py', 'survey/bootstrap.py', 'survey/io.py')]
    receipt = {
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()),
        'hostname': platform.node(), 'python': platform.python_version(),
        'torch': str(torch.__version__), 'numpy': np.__version__, 'cuda': torch.version.cuda,
        'device': args.device, 'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
        'sources_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    (output / 'procedencia.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'sources_sha256'}, indent=2), flush=True)
    nb = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': platform.python_version()},
    }, 'cells': [markdown('# Validación de comparación a igual cómputo\n\n'
                         f'Dispositivo: {args.device}. Código del notebook 23; '
                         'procedencia en procedencia.json. Modelos y corpus de juguete.') ]}
    scope = {'project_root': ROOT, 'validation_device': args.device, 'validation_output': output}
    reviewed = []
    failed = False
    for index, cell in enumerate(cells):
        print(f'Comprobación {index + 1}/{len(cells)}...', flush=True)
        source = ''.join(cell['source'])
        captured = io.StringIO()
        started = time.perf_counter()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                exec(compile(source, f'nb23_celda_{index + 1}', 'exec'), scope)
                if args.device == 'cuda':
                    torch.cuda.synchronize()
            observation = observations[index]
        except Exception:
            failed = True
            traceback.print_exc(file=captured)
            observation = 'La celda falló; revisar el error. No se considera cumplida su comprobación.'
        text = captured.getvalue()
        print(text, end='', flush=True)
        print(f'Duración: {time.perf_counter() - started:.2f} s', flush=True)
        nb['cells'].extend([
            {'cell_type': 'code', 'metadata': {}, 'source': source.splitlines(True),
             'execution_count': index + 1, 'outputs': [
                 {'output_type': 'stream', 'name': 'stdout', 'text': text.splitlines(True)}]},
            markdown('**Observaciones.** ' + observation),
        ])
        reviewed.append(observation)
        _save_notebook(output, nb)
        if failed:
            break
    nb['cells'].append(markdown('## Observación general\n\n' + '\n\n'.join(reviewed)
        + '\n\nPruebas de ingeniería con datos sintéticos. No seleccionan hiperparámetros, '
          'no aprueban la política/margen y no sustituyen tokenizadores ni corpus reales. '
          'Siguen pendientes su validación real y el protocolo del régimen principal.'))
    _save_notebook(output, nb)
    print('Evidencia guardada:', output, flush=True)
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
