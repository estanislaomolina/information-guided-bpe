"""Adquirir prefijos reservados con apertura explícita y trazabilidad (#31).

Mantiene separadas las reservas del corpus de entrenamiento. La elección de
shards depende solo de semilla/URL y los límites se fijan antes de leer texto.
No entrena modelos ni calcula pérdidas; los prefijos no equivalen a las
fuentes completas ni a una muestra aleatoria de sus documentos.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.request
from . import dolma_disk


def write_json(path,value):
    part=Path(str(path)+'.part')
    part.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    part.replace(path)


def acquire(config:dict, root:Path)->dict:
    """Descargar 4 rangos HTTP exactos; escribir recibo antes de la apertura."""
    if config.get('format')!='reserve_preparation_v1' or len(config.get('authorization',''))<16:
        raise ValueError('Configuración y autorización explícitas requeridas')
    if config['purpose']!='independence_audit_only_no_predictive_metrics':
        raise ValueError('Apertura limitada de integridad')
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    raw=urllib.request.urlopen(config['url_list'],timeout=30).read()
    if hashlib.sha256(raw).hexdigest()!=config['url_list_sha256']:
        raise ValueError('Lista de shards cambió')
    shards=dolma_disk.select_shards(raw.decode(),{s:config['shards_per_source'] for s in config['sources']},config['selection_seed'])
    receipt_path=root/'opening_receipt.json'
    identity={'config':config,'shards':shards}
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['identity']!=identity:raise ValueError('Otra apertura: usar carpeta nueva')
    else:
        receipt=dict(status='opening_registered',opened_at_utc=datetime.now(timezone.utc).isoformat(),
                     identity=identity,source_files=[],purpose=config['purpose'],losses_computed=False,models_evaluated=False)
        write_json(receipt_path,receipt)
    (root/'urls_v1_7.txt').write_bytes(raw)
    for shard in shards:
        source=shard['url'].split('/')[-2]
        target=root/(source+'.gz.prefix');sidecar=root/(source+'.download.json')
        if sidecar.exists():
            record=json.loads(sidecar.read_text())
            if record['url']!=shard['url'] or dolma_disk.sha(target)!=record['sha256']:
                raise ValueError('Prefijo local incompatible')
        else:
            last=config['compressed_prefix_bytes_per_source']-1
            headers=root/(source+'.headers.txt');part=Path(str(target)+'.part')
            command=['curl','-fsSL','--retry','2','--retry-all-errors','--connect-timeout','20','--max-time','240',
                     '--range',f'0-{last}','--max-filesize',str(last+1),'-D',str(headers),shard['url'],'-o',str(part)]
            result=subprocess.run(command,capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr)
            h=headers.read_text().lower()
            if f'content-range: bytes 0-{last}/' not in h or part.stat().st_size!=last+1:
                raise ValueError('No se entregó el rango HTTP exacto')
            part.replace(target)
            record=dict(source=source,url=shard['url'],path=target.name,bytes=target.stat().st_size,sha256=dolma_disk.sha(target),
                        etag=re.findall(r'^etag:\s*(.+)$',h,re.M)[-1].strip() if 'etag:' in h else None,
                        range=f'bytes=0-{last}',url_list_sha256=config['url_list_sha256'])
            write_json(sidecar,record)
        receipt['source_files']=[x for x in receipt['source_files'] if x['source']!=source]+[record]
        write_json(receipt_path,receipt)
        print('Reserva adquirida:',source,record['bytes'],'bytes comprimidos',flush=True)
    receipt['status']='prefixes_acquired_not_yet_crossed';write_json(receipt_path,receipt)
    return receipt


def prepare_candidate_pool(config:dict, raw_root:Path, output:Path, *, main_manifest_path:Path|None=None)->dict:
    """Agrupar candidatos reservados sin convertirlos en datos de entrenamiento.

    Reutiliza únicamente las primitivas de agrupación SQLite del preparador:
    hosts, exactas y MinHash/Jaccard, antes de cualquier aceptación. No invoca
    su ingesta/partición de train. Los textos quedan locales y los prefijos de
    cada fuente se fijan por presupuesto antes de conocer el cruce externo.
    """
    from collections import Counter
    from . import reserve_overlap, dolma_pilot
    raw_root,output=Path(raw_root),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    opening=json.loads((raw_root/'opening_receipt.json').read_text())
    if opening['identity']['config']!=config:raise ValueError('Otra apertura/configuración')
    files={x['source']:x for x in opening['source_files']}
    if set(files)!=set(config['sources']):raise ValueError('Faltan fuentes')
    identity=dict(format='reserve_candidate_pool_v1',config=config,inputs=files)
    db=dolma_disk._open(output/'candidate_workspace.sqlite3',identity,64)
    try:
        for source in config['sources']:
            if dolma_disk._get(db,'candidate_done:'+source,False):continue
            path=raw_root/files[source]['path']
            if dolma_disk.sha(path)!=files[source]['sha256']:raise ValueError('Prefijo alterado')
            db.execute('DELETE FROM records WHERE source=?',(source,))
            counts=Counter();used=0
            for line in dolma_disk.iter_prefix_lines(path,config['max_decompressed_bytes_per_source'],{}):
                row=json.loads(line);counts['scanned_before_budget']+=1
                text=row.get('text')
                if not isinstance(text,str):counts['missing_text']+=1;continue
                size=len(text.encode('utf-8'))
                if not config['min_document_bytes']<=size<=config['max_document_bytes']:
                    counts['outside_size_bounds']+=1;continue
                if used+size>config['candidate_text_bytes_per_source']:break
                source_id=str(row.get('id',counts['scanned_before_budget']))
                host=reserve_overlap._host(row)
                anchor=host if host else 'source_id:'+source+':'+source_id
                digest=hashlib.sha256(text.encode('utf-8')).hexdigest()
                db.execute('INSERT INTO records(id,source_id,source,host,text,size,sort_key) VALUES(?,?,?,?,?,?,?)',
                           (digest,source_id,source,anchor,text,size,dolma_pilot.signature([config['selection_seed'],source,source_id,digest])))
                used+=size;counts['candidate_documents']+=1
                if counts['candidate_documents']%256==0:db.commit()
            counts['candidate_text_bytes']=used
            dolma_disk._put(db,'candidate_counts:'+source,dict(counts))
            dolma_disk._put(db,'candidate_done:'+source,True);db.commit()
            print('Pool reservado:',source,dict(counts),flush=True)
        db.execute('INSERT OR IGNORE INTO parents SELECT host,host FROM records');db.commit()
        # La semilla de MinHash es la del corpus principal, no la de selección de shards.
        main_manifest_path=Path(main_manifest_path) if main_manifest_path is not None else Path(__file__).resolve().parents[3]/'docs/datos/dolma_scale_main_v1_manifest.json'
        manifest=json.loads(main_manifest_path.read_text())
        if dolma_disk.sha(main_manifest_path)!=config['main_manifest_sha256']:
            raise ValueError('Manifiesto principal incompatible')
        dolma_disk._cluster(db,manifest['config'],128,None)
        summary=dict(format='reserve_candidate_pool_v1',status='grouped_pending_external_audit',config=config,
                     source_counts={s:dolma_disk._get(db,'candidate_counts:'+s) for s in config['sources']},
                     retained_documents=db.execute('SELECT count(*) FROM retained').fetchone()[0],
                     duplicates=dict(db.execute('SELECT name,value FROM counts')),losses_computed=False)
        write_json(output/'candidate_pool.json',summary)
        return summary
    finally:db.close()
