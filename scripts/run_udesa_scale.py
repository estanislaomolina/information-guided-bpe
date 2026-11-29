"""Ejecutar un barrido acotado en la GPU del laboratorio S004.

Usa la configuración versionada, consulta ocupación antes de empezar y limita
la cantidad de celdas/tiempo. El presupuesto explícito de pared rige todos
los días; un mantenimiento conocido puede indicarse con --stop-at y zona
horaria (por ejemplo 2026-11-20T07:00:00-03:00).
No mata procesos ajenos ni abre reservas. Las celdas terminadas se reutilizan
solo si las firmas de datos/código/configuración coinciden.

Reanudación (#13): una celda que no termina dentro del presupuesto temporal
guarda su estado completo y se detiene; la próxima ejecución con la misma firma
continúa desde ese paso. No se infiere un cierre diario: la GPU se usa todo
el día salvo mantenimiento. Los cortes son cooperativos y guardar un estado
puede exceder el instante límite; el margen no constituye un apagado forzado.

Ejemplo: python scripts/run_udesa_scale.py --grid smoke --limit 2
"""
from datetime import datetime
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from information_guided_bpe import lm
from information_guided_bpe.survey import scale,scale_run
from information_guided_bpe.survey.resources import (
    assigned_cells, execution_budget, stopping_signals, worker_lock)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/scale_dolma_gpu_v1.json'))
    parser.add_argument('--grid',default='smoke',help='Una o varias grillas separadas por coma')
    parser.add_argument('--limit',type=int,default=2)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--worker-index',type=int,default=0)
    parser.add_argument('--plan',action='store_true',help='Mostrar reparto sin consultar CUDA ni entrenar')
    parser.add_argument('--max-seconds',type=int)
    parser.add_argument('--execute-main-session',action='store_true',help='Solicitar explícitamente una sesión principal; no se activa por elegir config')
    parser.add_argument('--checkpoint-seconds',type=float,help='Cadencia operativa; por defecto 300 s si no está en config')
    parser.add_argument('--stop-at',help='Mantenimiento: fecha ISO con zona horaria explícita')
    parser.add_argument('--maintenance-margin-seconds',type=int,default=300)
    args=parser.parse_args()
    config=json.loads((ROOT/args.config).read_text())
    if args.max_seconds is None:
        args.max_seconds=config.get('session_policy',{}).get('default_max_seconds',1800)
    if args.limit<1 or args.max_seconds<1:parser.error('Límites positivos')
    if config.get('kind')=='main_comparison':
        if not args.plan and not args.execute_main_session:
            parser.error('La matriz principal requiere --execute-main-session explícito')
        from information_guided_bpe.survey.protocol_lock import validate
        try:
            protocol=validate(ROOT,args.config,execution=not args.plan)
        except (ValueError,OSError) as error:
            parser.error(str(error))
        print(json.dumps({'main_protocol':protocol},ensure_ascii=False),flush=True)
    elif args.execute_main_session:
        parser.error('--execute-main-session exige configuración principal congelada')
    if config.get('status')=='preflight_only' or config.get('main_launch_enabled') is False:
        parser.error('Configuración de preflight: no autoriza entrenamiento; usar prepare_scale_preflight.py')
    checkpoint=args.checkpoint_seconds if args.checkpoint_seconds is not None else config.get('checkpoint_seconds',300)
    if isinstance(checkpoint,bool) or not math.isfinite(checkpoint) or checkpoint<=0:
        parser.error('checkpoint-seconds debe ser finito positivo')
    config['checkpoint_seconds']=checkpoint
    now=datetime.now(ZoneInfo('America/Argentina/Buenos_Aires'))
    started=time.perf_counter()
    try:
        stop_at=datetime.fromisoformat(args.stop_at.replace('Z','+00:00')) if args.stop_at else None
        budget=execution_budget(args.max_seconds,now,stop_at=stop_at,
                                margin_seconds=args.maintenance_margin_seconds)
    except ValueError as error:
        parser.error(str(error))
    try:
        cells=assigned_cells(config,[g.strip() for g in args.grid.split(',')],args.workers,args.worker_index)
    except ValueError as error:
        parser.error(str(error))
    if not cells:parser.error('No hay celdas asignadas a este worker')
    if args.plan:
        print(json.dumps({'worker_index':args.worker_index,'workers':args.workers,
                          'assigned_cells':cells,'active_limit_per_session':args.limit,
                          'scope':'Plan de reparto; firmas se validan al ejecutar, sin CUDA'},ensure_ascii=False))
        return
    # El reparto se calcula antes de CUDA. --limit cuenta celdas activas, no
    # resultados ya terminados: relanzar avanza al siguiente trabajo asignado.
    import torch
    if not torch.cuda.is_available():parser.error('Este runner requiere CUDA disponible')
    query=subprocess.run(['nvidia-smi','--id=0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,check=True)
    utilization,memory=(int(x.strip()) for x in query.stdout.strip().split(','))
    if utilization>10 or memory>1024:
        parser.error(f'GPU ocupada ({utilization}% / {memory} MiB); no se inicia otra carga')
    duration=[]
    print(json.dumps({'gpu':torch.cuda.get_device_name(),'grid':args.grid,'cells':len(cells),'budget_seconds':budget,
                      'worker_index':args.worker_index,'workers':args.workers,
                      'checkpoint_seconds':checkpoint,
                      'started_local':now.isoformat(),'stop_at':stop_at.isoformat() if stop_at else None,
                      'maintenance_margin_seconds':args.maintenance_margin_seconds},ensure_ascii=False),flush=True)
    with worker_lock(ROOT/config['output_root'],args.worker_index,args.workers), stopping_signals() as requested:
        deadline=lambda step:requested.requested or time.perf_counter()-started>=budget
        active=0
        for cell in cells:
            if requested.requested or time.perf_counter()-started>=budget-60:
                print('Presupuesto temporal agotado o parada pedida; estados conservados',flush=True)
                break
            completed=(ROOT/config['output_root']/scale_run.cell_id(cell)/'result.json').exists()
            if not completed and active>=args.limit:
                break
            tick=time.perf_counter()
            if not completed:active+=1
            try:
                # También pasar por run_cell al reutilizar: su firma debe
                # corresponder a los datos/código/configuración actuales.
                result=scale_run.run_cell(cell,config,ROOT,backend='torch',should_stop=deadline)
            except lm.TrainingInterrupted as stop:
                print(json.dumps({'cell':cell,'interrupted':str(stop),
                                  'stop_signal':requested.signum,
                                  'seconds_this_attempt':time.perf_counter()-tick},ensure_ascii=False),flush=True)
                break
            duration.append(time.perf_counter()-tick)
            print(json.dumps({'cell':result['cell'],'reused_complete':completed,'metrics':result['metrics'],
                              'train':{k:v for k,v in result['train'].items() if k!='history'},
                              'seconds_this_attempt':duration[-1]},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
