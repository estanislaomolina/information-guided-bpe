"""Ejecutar solo las dos celdas acotadas de calibración final del notebook 21.

Requiere un bundle local identificado por hash; no descarga corpus ni lanza
la matriz principal. El notebook contiene las llamadas y el análisis; este
orquestador conserva salida y procedencia incluso si una celda falla.
"""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    args=parser.parse_args()
    bundle=args.bundle.resolve(strict=True)
    output=args.out_dir.resolve()
    output.mkdir(parents=True,exist_ok=False)
    # El notebook 21 original es una sección de 06_regimen_principal (unificación del 29/11/2026).
    notebook=ROOT/'notebooks/06_regimen_principal.ipynb'
    source=json.loads(notebook.read_text())
    cells=[c for c in source['cells'] if 'calibrate_main_inputs_cuda' in c.get('metadata',{}).get('tags',[])]
    if len(cells)!=2:raise ValueError('Revisar estructura del notebook 21')
    paths=[Path(__file__),notebook,*sorted((ROOT/'src/information_guided_bpe').rglob('*.py'))]
    receipt=dict(status='running',recorded_at_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
        sources_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        bundle_sha256=hashlib.sha256((bundle/'calibration_bundle.json').read_bytes()).hexdigest(),
        limits=dict(gpu_phase_seconds=600,warmup_updates_per_rule=100,measured_updates_per_rule=500),
        gpu_main_training_executed=False)
    evidence=dict(nbformat=4,nbformat_minor=5,metadata=source['metadata'],cells=[])
    scope=dict(project_root=ROOT,bundle_root=bundle,calibration_output=output)
    def save():
        (output/'procedencia.json').write_text(json.dumps(receipt,indent=2)+'\n')
        (output/'calibration_execution.ipynb').write_text(json.dumps(evidence,ensure_ascii=False,indent=1)+'\n')
    save()
    try:
        for i,cell in enumerate(cells,1):
            print(f'Celda {i}/2: '+('verificar/codificar CPU' if i==1 else 'calibración GPU acotada'),flush=True)
            captured=io.StringIO()
            tick=time.perf_counter()
            try:
                with redirect_stdout(captured),redirect_stderr(captured):
                    exec(compile(''.join(cell['source']),f'nb21_calibration_{i}','exec'),scope)
            except BaseException:
                traceback.print_exc(file=captured)
                raise
            finally:
                text=captured.getvalue()
                print(text,end='',flush=True)
                evidence['cells'].append(dict(cell_type='code',id=cell['id'],source=cell['source'],
                    metadata=cell['metadata'],execution_count=i,
                    outputs=[dict(output_type='stream',name='stdout',text=text.splitlines(True))]))
                receipt[f'cell_{i}_seconds']=time.perf_counter()-tick
                save()
        receipt['status']='calibration_complete'
    except BaseException as error:
        receipt.update(status='incomplete',error=f'{type(error).__name__}: {error}')
        raise
    finally:save()


if __name__=='__main__':main()
