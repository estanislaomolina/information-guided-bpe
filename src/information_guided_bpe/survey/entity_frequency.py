"""Contar entidades sobre train completo con estado SQLite reanudable en CPU.

La misma etiqueta/modelo se aplica a todo train, independientemente de BPE.
Los nombres y frecuencias son corpus local: nunca se versionan. Un único padre
confirma conteos y offset juntos; lectura adelantada de workers no se confirma.
"""
from __future__ import annotations
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
from pathlib import Path
import signal
import sqlite3
import time
from .dolma_disk import sha

_NLP=None
_LABELS=None


def _initialize(model,labels):
    global _NLP,_LABELS
    import spacy
    _NLP=spacy.load(model,disable=['tagger','parser','attribute_ruler','lemmatizer'])
    _LABELS=set(labels)


def _count(batch):
    counts=Counter();text_bytes=0
    texts=[json.loads(line)['texts']['en'] for line in batch]
    for text,doc in zip(texts,_NLP.pipe(texts,batch_size=64)):
        text_bytes+=len(text.encode('utf-8'))
        counts.update(entity.text for entity in doc.ents if entity.label_ in _LABELS)
    return len(texts),text_bytes,dict(counts)


def count_train(path:Path,output:Path,config:dict,*,workers=4,max_seconds=3600,batch_size=256,expected_documents=None,expected_text_bytes=None,should_stop=None):
    if min(workers,max_seconds,batch_size)<1:raise ValueError('Límites positivos')
    path,output=Path(path),Path(output);output.mkdir(parents=True,exist_ok=True)
    if path.stat().st_size==0:raise ValueError('Train vacío')
    identity={'input_sha256':sha(path),'ner':config['ner'],
              'runtime':{'python':platform.python_version(),**{n:importlib.metadata.version(n) for n in ('spacy','en-core-web-sm','numpy')}},
              'code_sha256':sha(Path(__file__)), 'expected_documents':expected_documents,'expected_text_bytes':expected_text_bytes}
    if identity['runtime']['spacy']!=config['ner']['spacy_version'] or identity['runtime']['en-core-web-sm']!=config['ner']['version']:
        raise ValueError('Versiones NER incompatibles')
    lock=output/'writer.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    db=None;pool=None;stop=[False];previous={}
    started=time.perf_counter()
    try:
        db=sqlite3.connect(output/'entity_counts.sqlite3')
        db.executescript('CREATE TABLE IF NOT EXISTS entities(text TEXT PRIMARY KEY,n INTEGER NOT NULL);CREATE TABLE IF NOT EXISTS state(k TEXT PRIMARY KEY,v TEXT);')
        get=lambda k,default:json.loads(row[0]) if (row:=db.execute('SELECT v FROM state WHERE k=?',(k,)).fetchone()) else default
        put=lambda k,v:db.execute('INSERT OR REPLACE INTO state VALUES(?,?)',(k,json.dumps(v,sort_keys=True)))
        old=get('identity',None)
        if old is not None and old!=identity:raise ValueError('Otra entrada/código/modelo: no se puede mezclar conteos')
        put('identity',identity);db.commit()
        position=get('offset',0);documents=get('documents',0);text_bytes=get('text_bytes',0);elapsed=get('elapsed_seconds',0)
        if get('complete',False):return get('report',{})
        for sig in (signal.SIGINT,signal.SIGTERM):
            previous[sig]=signal.getsignal(sig);signal.signal(sig,lambda signum,frame:stop.__setitem__(0,True))
        pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=_initialize,initargs=(config['ner']['model'],config['ner']['labels']))
        with path.open('rb') as handle:
            handle.seek(position);pending=deque();eof=False
            def submit():
                nonlocal eof
                batch=[]
                for _ in range(batch_size):
                    line=handle.readline()
                    if not line:eof=True;break
                    batch.append(line)
                if batch:pending.append((handle.tell(),pool.submit(_count,batch)))
            for _ in range(2*workers):
                submit()
                if eof:break
            while pending:
                offset,future=pending.popleft();count,size,counts=future.result()
                db.executemany('INSERT INTO entities(text,n) VALUES(?,?) ON CONFLICT(text) DO UPDATE SET n=n+excluded.n',counts.items())
                documents+=count;text_bytes+=size;position=offset
                for key,value in [('offset',position),('documents',documents),('text_bytes',text_bytes),('elapsed_seconds',elapsed+time.perf_counter()-started)]:put(key,value)
                db.commit()
                report=dict(status='in_progress',documents=documents,text_bytes=text_bytes,input_offset_bytes=position,input_file_bytes=path.stat().st_size,elapsed_seconds=elapsed+time.perf_counter()-started,workers=workers,unique_entities=db.execute('SELECT count(*) FROM entities').fetchone()[0],gpu_used=False,identity=identity)
                temp=output/'progress.json.part';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');temp.replace(output/'progress.json')
                if stop[0] or time.perf_counter()-started>=max_seconds or (should_stop is not None and should_stop(documents)):break
                if not eof:submit()
            complete=eof and not pending and position==path.stat().st_size
        if complete:
            if expected_documents is not None and documents!=expected_documents:raise ValueError('Cantidad de documentos incompatible')
            if expected_text_bytes is not None and text_bytes!=expected_text_bytes:raise ValueError('Bytes de texto incompatibles')
            report.update(status='complete',complete=True)
            put('complete',True)
        else:report['complete']=False
        put('report',report);db.commit()
        (output/'progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        return report
    finally:
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        if db is not None:db.close()
        for sig,handler in previous.items():signal.signal(sig,handler)
        lock.unlink(missing_ok=True)
