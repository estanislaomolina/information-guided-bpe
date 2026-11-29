"""Recibos de resultados y completitud para T1–T5, sin ejecutar experimentos.

El formato tidy existente conserva valores observados; estados/políticas y
hashes viven en recibos separados. Un faltante no se convierte en valor cero.
El auditor científico scale_audit sigue siendo obligatorio para declarar una
matriz principal verificada, no basta con encontrar archivos result.json.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from . import scale, scale_run


def validate_receipt(receipt: dict) -> None:
    required = ('run_id','manifest_sha256','split','policy','seeds','text_bytes','cost','status','artifact_sha256')
    if any(k not in receipt for k in required):
        raise ValueError('Recibo incompleto')
    for digest in (receipt['manifest_sha256'],*receipt['artifact_sha256'].values()):
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('SHA256 inválido')
    if receipt['status'] not in ('not_executed','incomplete','executed_unverified','verified','not_reached'):
        raise ValueError('Estado desconocido')
    if len(set(receipt['seeds']))!=len(receipt['seeds']):
        raise ValueError('Semillas repetidas')
    if receipt['status']=='not_executed':
        if receipt['text_bytes'] is not None or any(v is not None for v in receipt['cost'].values()):
            raise ValueError('No ejecutado no puede afirmar exposición/costo observado')
    elif receipt['status']!='incomplete' and (type(receipt['text_bytes']) is not int or receipt['text_bytes']<=0):
        raise ValueError('La ejecución debe identificar bytes positivos')
    for value in receipt['cost'].values():
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0):
            raise ValueError('Costo inválido')
    if receipt['status']=='not_reached' and receipt.get('metric') is not None:
        raise ValueError('Un corte no alcanzado no tiene resultado interpolado')


def run_inventory(root: Path, config: dict) -> list[dict]:
    """Identificar ocho celdas y sus cortes sin inferir métricas inexistentes.

    executed_unverified solo afirma que existe un recibo coherente. El cierre
    verified exige scale_audit.audit y sus comprobaciones de datos/artefactos.
    """
    root=Path(root);rows=[]
    for cell in scale.expand_grids(config):
        folder=root/config['output_root']/scale_run.cell_id(cell)
        path=folder/'result.json'
        if not path.exists():
            state='incomplete' if any((folder/n).exists() for n in ('started.json',scale_run.STATE_FILE)) else 'not_executed'
            rows.append(dict(cell=cell,status=state,policy='equal_exposure',metrics=None,cost=None,result_sha256=None))
            rows.append(dict(cell=cell,status=state,policy='bpe_checkpoint_v1',metrics=None,cost=None,result_sha256=None))
            continue
        result=json.loads(path.read_text())
        if result['cell']!=cell or result.get('synthetic') is not False:
            raise ValueError('Resultado de otra celda o sintético')
        if any((folder/n).exists() for n in ('started.json',scale_run.STATE_FILE)):
            raise ValueError('Resultado aparentemente final con estado pendiente')
        signature=scale_run.fingerprint(dict(cell=cell,config=scale_run.run_config(config),backend='torch',provenance=result['provenance']))
        if result['signature']!=signature:raise ValueError('Firma de configuración incompatible')
        digest=scale_run.file_sha256(path)
        rows.append(dict(cell=cell,status='executed_unverified',policy='equal_exposure',metrics=result['metrics'],cost={k:result['train'][k] for k in ('train_flops','train_seconds','train_bytes')},result_sha256=digest))
        comparison=result['train'].get('compute_comparison')
        if comparison is None:raise ValueError('Falta estado explícito de comparación de cómputo')
        if comparison['status'] not in ('reached','not_reached'):raise ValueError('Estado de corte desconocido')
        plan=comparison['plan']
        expected='reached' if plan['final_flops']>=plan['target_flops'] else 'not_reached'
        if comparison['status']!=expected:raise ValueError('Estado de corte incompatible con su presupuesto')
        if comparison['status']=='not_reached':
            if (folder/scale_run.COMPUTE_FOLDER).exists():raise ValueError('Artefacto de corte no alcanzado')
            rows.append(dict(cell=cell,status='not_reached',policy='bpe_checkpoint_v1',metrics=None,cost=None,result_sha256=digest))
        else:
            receipt=folder/scale_run.COMPUTE_FOLDER/'comparison.json'
            if scale_run.file_sha256(receipt)!=comparison['receipt_sha256']:raise ValueError('Recibo de corte alterado')
            saved=json.loads(receipt.read_text())
            if saved['run_signature']!=signature:raise ValueError('Corte de otra corrida')
            for name,sha in saved['files'].items():
                if scale_run.file_sha256(receipt.parent/name)!=sha:raise ValueError('Artefacto de corte alterado')
            rows.append(dict(cell=cell,status='executed_unverified',policy='bpe_checkpoint_v1',metrics={k:saved[k] for k in ('bpb','loss_cv')},cost={'train_flops':saved['row']['train_flops']},result_sha256=digest))
    return rows
