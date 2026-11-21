"""Validar el protocolo principal congelado antes de consultar o usar CUDA.

La identidad científica se comprueba también en --plan; las entradas grandes,
versiones del entorno y espacio libre se verifican solo al solicitar ejecución.
No modifica estados ni archiva silenciosamente una corrida incompatible.
"""
from __future__ import annotations
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
from .scale_run import file_sha256
from .scale import expand_grids


def validate(root: Path, config_path: Path, *, execution: bool = False) -> dict:
    root = Path(root)
    config_path = root / config_path
    config = json.loads(config_path.read_text())
    if config.get('kind') != 'main_comparison' or config.get('status') != 'frozen':
        raise ValueError('Se requiere protocolo principal congelado')
    lock = json.loads((root / config['protocol_lock']).read_text())
    if file_sha256(config_path) != lock['config_sha256']:
        raise ValueError('Configuración principal modificada: no iniciar ni reanudar')
    for relative, digest in lock['source_sha256'].items():
        if file_sha256(root / relative) != digest:
            raise ValueError(f'Código congelado incompatible: {relative}')
    cells = expand_grids(config)
    observed = {(c['rule'], c['model_seed'], c['model'], c['vocab_size'], c['data_multiplier']) for c in cells}
    expected = {(r, s, 'xl', 32768, 1) for r in ('bpe', 'information') for s in range(3)}
    expected |= {(r, 0, 'xl', 32768, 1) for r in ('bpe_a', 'dispersion')}
    if len(cells) != 8 or observed != expected:
        raise ValueError('La matriz no corresponde a los ocho modelos del survey')
    report = dict(status='identity_verified',cells=len(cells),config_sha256=lock['config_sha256'],
                  input_hashes_verified=False,runtime_verified=False,gpu_used=False)
    if execution:
        runtime = {'python': platform.python_version(),
                   **{name: importlib.metadata.version(name) for name in ('torch', 'numpy')}}
        if runtime != lock['runtime']:
            raise ValueError(f'Entorno incompatible con calibración: {runtime}')
        for relative, digest in lock['input_sha256'].items():
            if file_sha256(root / relative) != digest:
                raise ValueError(f'Entrada principal incompatible: {relative}')
        output = root / config['output_root']
        parent = output
        while not parent.exists():
            parent = parent.parent
        free = shutil.disk_usage(parent).free
        if free < config['resource_policy']['min_free_bytes_before_session']:
            raise ValueError('Espacio libre insuficiente antes de la sesión principal')
        report.update(input_hashes_verified=True,runtime_verified=True,free_bytes=free)
    return report
