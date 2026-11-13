"""Ejecutar un barrido acotado en la GPU del laboratorio S004.

Usa la configuración versionada, consulta ocupación antes de empezar y limita
la cantidad de celdas/tiempo. El horario publicado de acceso remoto no se usa
como una prohibición independiente de cómputo. Conserva un margen antes de
las 07:00 de los días hábiles para evitar el reinicio matutino del laboratorio.
No mata procesos ajenos ni abre reservas. Las celdas terminadas se reutilizan
solo si las firmas de datos/código/configuración coinciden.

Reanudación (#13): una celda que no termina dentro del presupuesto temporal
guarda su estado completo y se detiene; la próxima ejecución con la misma firma
continúa desde ese paso. Pendiente: el margen de las 07:00 quedó desactualizado
(la GPU se usa todo el día salvo mantenimiento); se conserva hasta confirmar
los horarios concretos de mantenimiento.

Ejemplo: python scripts/run_udesa_scale.py --grid smoke --limit 2
"""
from datetime import datetime
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe import lm
from information_guided_bpe.survey import scale,scale_run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/scale_dolma_gpu_v1.json'))
    parser.add_argument('--grid',default='smoke')
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--max-seconds',type=int,default=1800)
    args=parser.parse_args()
    if args.limit<1 or args.max_seconds<1:parser.error('Límites positivos')
    config=json.loads((ROOT/args.config).read_text())
    now=datetime.now(ZoneInfo('America/Argentina/Buenos_Aires'))
    if now.weekday()<5 and now.hour<7:
        close=now.replace(hour=7,minute=0,second=0,microsecond=0)
        available=(close-now).total_seconds()-300
    else:
        available=args.max_seconds
    budget=min(args.max_seconds,available)
    if budget<300:parser.error('No queda margen antes del cierre diario')
    import torch
    if not torch.cuda.is_available():parser.error('Este runner requiere CUDA disponible')
    query=subprocess.run(['nvidia-smi','--id=0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,check=True)
    utilization,memory=(int(x.strip()) for x in query.stdout.strip().split(','))
    if utilization>10 or memory>1024:
        parser.error(f'GPU ocupada ({utilization}% / {memory} MiB); no se inicia otra carga')
    cells=[c for c in scale.expand_grids(config) if c['grid']==args.grid][:args.limit]
    if not cells:parser.error('La grilla no tiene celdas nuevas (ver deduplicación entre grillas)')
    started=time.perf_counter();duration=[]
    deadline=lambda step:time.perf_counter()-started>=budget
    print(json.dumps({'gpu':torch.cuda.get_device_name(),'grid':args.grid,'cells':len(cells),'budget_seconds':budget,
                      'started_local':now.isoformat()},ensure_ascii=False),flush=True)
    for cell in cells:
        if time.perf_counter()-started>=budget-60:
            print('Presupuesto temporal agotado antes de iniciar otra celda; resultados completos conservados',flush=True)
            break
        tick=time.perf_counter()
        try:
            result=scale_run.run_cell(cell,config,ROOT,backend='torch',should_stop=deadline)
        except lm.TrainingInterrupted as stop:
            print(json.dumps({'cell':cell,'interrupted':str(stop),'seconds_this_attempt':time.perf_counter()-tick},
                             ensure_ascii=False),flush=True)
            break
        duration.append(time.perf_counter()-tick)
        print(json.dumps({'cell':result['cell'],'metrics':result['metrics'],'train':{k:v for k,v in result['train'].items() if k!='history'},
                          'seconds_this_attempt':duration[-1]},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
