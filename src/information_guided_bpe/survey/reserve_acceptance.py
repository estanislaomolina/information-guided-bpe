"""Aceptar una cohorte reservada tras cruce de exposición, sin medir modelos.

El pool y su presupuesto se fijan antes del cruce. Se eliminan componentes
completos si cualquier miembro tiene copia detectada o host compartido; no se
modifica train. Se amplía la referencia con Dolma histórico disponible. Las
firmas aproximadas conservan los falsos negativos documentados de MinHash.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from . import dolma_disk,reserve_overlap
from .reserve_preparation import write_json


def _references(root, main_folder, manifest):
    entries={s:{**e,'path':str((main_folder/e['path']).resolve())} for s,e in manifest['splits'].items()}
    historical={};seen={e['sha256'] for e in entries.values()}
    for folder in ('dolma_scale_pilot_v1','dolma_pilot_v1'):
        for split in ('train','signal_dev','model_dev'):
            path=root/'data'/folder/(split+'.jsonl')
            if not path.exists():continue
            digest=dolma_disk.sha(path)
            if digest in seen:continue
            seen.add(digest)
            with path.open('rb') as handle:count=sum(bool(line.strip()) for line in handle)
            historical[f'historical_{folder}_{split}']=dict(path=str(path.resolve()),sha256=digest,fragments=count)
    return entries,historical


def accept(root:Path, raw_root:Path, pool:Path, main_audit:Path, output:Path, policy:dict, *, workers=4):
    root,raw_root,pool,main_audit,output=map(Path,(root,raw_root,pool,main_audit,output))
    if policy.get('format')!='reserve_acceptance_v1' or policy.get('quality_metrics_used') is not False:
        raise ValueError('Política de integridad fijada antes de aceptación')
    opening=json.loads((raw_root/'opening_receipt.json').read_text());config=opening['identity']['config']
    main_folder=root/'data/dolma_scale_main_v1'
    manifest=json.loads((main_folder/'manifest.json').read_text())
    initial=json.loads((main_audit/'reserve_overlap_report.json').read_text())
    if initial['manifest_sha256']!=config['main_manifest_sha256'] or initial['losses_computed']:
        raise ValueError('Cruce principal incompatible')
    output.mkdir(parents=True,exist_ok=True)
    refs,historical=_references(root,main_folder,manifest)
    db_path=output/'exposure_index.sqlite3'
    if not db_path.exists():
        source=sqlite3.connect(main_audit/'overlap_workspace.sqlite3');target=sqlite3.connect(db_path)
        try:source.backup(target)
        finally:source.close();target.close()
    db=sqlite3.connect(db_path)
    try:
        identity={'main_manifest_sha256':config['main_manifest_sha256'],'historical':historical}
        old=reserve_overlap._meta(db,'extended_reference_identity')
        if old is not None and old!=identity:raise ValueError('Referencias históricas cambiaron: salida nueva')
        reserve_overlap._set_meta(db,'extended_reference_identity',identity)
        # Solo se anexan referencias de exposición; no se preparan ni redistribuyen datos.
        history_manifest={'config':manifest['config'],'splits':historical}
        if historical:reserve_overlap.index_prepared(db,Path('/'),history_manifest,reserve_overlap.Signer(manifest['config']),historical,workers=workers)
        reserve_overlap._set_meta(db,'manifest_splits',{**refs,**historical});db.commit()
        signer=reserve_overlap.Signer(manifest['config']);cross={}
        for source in config['sources']:
            target=output/('combined_hits_'+source+'.jsonl')
            with target.open('w') as handle:
                cross[source]=reserve_overlap.scan_reserve(db,Path('/'),signer,source,raw_root/(source+'.gz.prefix'),handle,
                                                          limit_bytes=config['max_decompressed_bytes_per_source'],min_bytes=config['min_document_bytes'])
            print('Cruce combinado:',source,cross[source]['documents_with_any_hit'],'con coincidencias',flush=True)
    finally:db.close()
    pool_summary=json.loads((pool/'candidate_pool.json').read_text())
    if pool_summary['config']!=config or pool_summary['status']!='grouped_pending_external_audit':
        raise ValueError('Pool/configuración incompatible')
    pdb=sqlite3.connect(pool/'candidate_workspace.sqlite3')
    try:
        blocked=set()
        for source in config['sources']:
            for line in (output/('combined_hits_'+source+'.jsonl')).open():
                hit=json.loads(line)
                for (anchor,) in pdb.execute('SELECT host FROM records WHERE source=? AND source_id=?',(source,str(hit['reserve_id']))):
                    blocked.add(dolma_disk._find(pdb,anchor))
        groups=defaultdict(list)
        for (anchor,) in pdb.execute('SELECT host FROM parents').fetchall():groups[dolma_disk._find(pdb,anchor)].append(anchor)
        # Conservar URL original (solo metadatos); no se inventa una URL de host.
        urls={}
        for source in config['sources']:
            for row in reserve_overlap.iter_reserve_rows(raw_root/(source+'.gz.prefix'),limit_bytes=config['max_decompressed_bytes_per_source']):
                url=(row.get('metadata') or {}).get('url') or row.get('url')
                if url:urls[(source,str(row.get('id')))]=url
        paths={s:output/(s+'.jsonl') for s in config['sources']}
        handles={s:p.open('w') for s,p in paths.items()}
        counts={s:Counter() for s in config['sources']};accepted_groups=set();original_groups=set()
        try:
            for digest,source_id,source,anchor,text,size in pdb.execute('SELECT r.id,r.source_id,r.source,r.host,r.text,r.size FROM retained t JOIN records r ON r.seq=t.seq ORDER BY r.source,t.sort_key,t.kept_id'):
                group=dolma_disk._find(pdb,anchor)
                if group in blocked:counts[source]['excluded_documents']+=1;counts[source]['excluded_bytes']+=size;continue
                gid='reserved:'+hashlib.sha256(group.encode()).hexdigest()[:32]
                record=dict(id=hashlib.sha256((source+'|'+source_id+'|'+digest).encode()).hexdigest(),source=source,
                            source_id=source_id,group=gid,text=text,texts={'en':text},metadata={})
                if (source,source_id) in urls:record['metadata']['url']=urls[(source,source_id)]
                handles[source].write(json.dumps(record,ensure_ascii=False)+'\n')
                counts[source]['documents']+=1;counts[source]['text_bytes']+=size
                accepted_groups.add(gid);original_groups.update(groups[group])
        finally:
            for h in handles.values():h.close()
        pdb.commit()
    finally:pdb.close()
    # Verificación posterior, sobre el índice extendido, sin volver a firmar train.
    db=sqlite3.connect(db_path);verification={}
    try:
        signer=reserve_overlap.Signer(manifest['config'])
        for source,path in paths.items():
            with (output/('verification_hits_'+source+'.jsonl')).open('w') as handle:
                verification[source]=reserve_overlap.scan_reserve(db,Path('/'),signer,source,path,handle,
                    limit_bytes=config['max_decompressed_bytes_per_source'],min_bytes=config['min_document_bytes'])
            if verification[source]['documents_with_any_hit']!=0:raise ValueError('La cohorte filtrada conserva coincidencias: revisar implementación')
    finally:db.close()
    total=sum(c['text_bytes'] for c in counts.values())
    eligible=sum(c['text_bytes']>=policy['min_bytes_per_accepted_source'] for c in counts.values())
    if total<policy['min_total_text_bytes'] or len(accepted_groups)<policy['min_total_groups'] or eligible<policy['min_accepted_sources']:
        raise ValueError('La cohorte no cumple el piso de viabilidad fijado; no expandir automáticamente')
    final=output/'final_test.jsonl'
    with final.open('wb') as target:
        for source in sorted(paths):
            with paths[source].open('rb') as source_file:
                while block:=source_file.read(1<<20):target.write(block)
    write_json(output/'groups.json',dict(groups=sorted(accepted_groups),original_groups=sorted(original_groups)))
    result=dict(format='dolma_reserved_cohort_v1',status='accepted_for_future_predictive_evaluation',
      recorded_at_utc=datetime.now(timezone.utc).isoformat(),main_manifest_sha256=config['main_manifest_sha256'],
      opening_receipt_sha256=dolma_disk.sha(raw_root/'opening_receipt.json'),policy=policy,source_selection=config,
      reference_scope={'main':initial['splits_indexed'],'historical':historical},raw_crossing=cross,
      accepted_verification=verification,source_counts={s:dict(c) for s,c in counts.items()},
      text_bytes=total,documents=sum(c['documents'] for c in counts.values()),groups=len(accepted_groups),
      blocked_groups=len(blocked),file=final.name,file_sha256=dolma_disk.sha(final),file_bytes=final.stat().st_size,
      groups_file='groups.json',groups_sha256=dolma_disk.sha(output/'groups.json'),
      source_files={s:dict(file=p.name,sha256=dolma_disk.sha(p),bytes=p.stat().st_size) for s,p in paths.items()},
      text_opened_for_integrity=True,predictive_test_opened=False,losses_computed=False,models_evaluated=False,
      limitations=['Prefijos acotados no representativos; no independencia global de las fuentes',
                  'MinHash aproximado; paráfrasis/recortes pueden pasar','Pocos hosts en algunas fuentes limitan inferencia por fuente',
                  'Campo text duplicado con texts.en para compatibilidad del auditor y lector; bytes cuentan una sola copia'])
    write_json(output/'manifest.json',result)
    print('Cohorte aceptada:',result['documents'],'documentos',total,'bytes',len(accepted_groups),'grupos',flush=True)
    return result
