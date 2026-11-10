"""Muestra local acotada de Dolma con trazabilidad y grupos antes del split.

Decisión operativa: usar v1.7, cuatro prefijos HTTP Range, sin descargar shards
completos. Es un piloto de ingeniería, no una muestra representativa ni un test.
Agrupar hosts y copias (exactas/MinHash) antes de limitar bytes evita repartir
copias detectadas entre train/desarrollo. La detección aproximada es incompleta;
no certifica independencia de una fuente futura reservada.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit
import zlib

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def download(root: Path, config: dict) -> dict:
    """Descargar solo prefijos y exigir HTTP 206 con el rango y tamaño pedidos.

    Las respuestas y sus hashes se conservan localmente. Un recibo existente
    debe coincidir con el archivo; no se confunde un gzip truncado intencional
    con un shard completo. Nunca se recorre una fuente reservada.
    """
    folder=Path(root)/config['root']/'raw';folder.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for source in config['sources']:
        target=folder/(source['name']+'.gz.prefix');receipt=target.with_suffix('.receipt.json')
        if receipt.exists():
            entry=json.loads(receipt.read_text())
            if entry['url']!=source['url'] or entry['bytes']!=config['prefix_bytes'] or sha(target)!=entry['sha256']:
                raise ValueError('Prefijo existente incompatible; usar otro nombre de corpus')
        else:
            if any('/'+s+'/' in source['url'] for s in config['reserved_sources']):
                raise ValueError('Una fuente reservada no puede descargarse como train')
            headers=target.with_suffix('.headers.txt');partial=target.with_suffix('.part')
            last=config['prefix_bytes']-1
            command=['curl','-fsSL','--retry','2','--retry-all-errors','--connect-timeout','20','--max-time','180',
                     '--range',f'0-{last}','--max-filesize',str(config['prefix_bytes']),
                     '-D',str(headers),source['url'],'-o',str(partial)]
            completed=subprocess.run(command,capture_output=True,text=True)
            if completed.returncode:
                raise RuntimeError('No se descargó el rango acotado: '+completed.stderr.strip())
            text=headers.read_text().lower()
            if f'content-range: bytes 0-{last}/' not in text or partial.stat().st_size!=config['prefix_bytes']:
                raise ValueError('El servidor no entregó exactamente el prefijo solicitado')
            partial.replace(target)
            entry={**source,'bytes':target.stat().st_size,'sha256':sha(target),
                   'etag':re.findall(r'^etag:\s*(.+)$',text,re.M)[-1].strip() if 'etag:' in text else None,
                   'range':f'bytes=0-{last}','url_list_sha256':config['url_list_sha256']}
            write_json(receipt,entry)
        receipts.append(entry)
        print(source['name'],entry['bytes'],'bytes de prefijo verificados',flush=True)
    return {'sources':receipts,'compressed_bytes':sum(r['bytes'] for r in receipts)}


def cluster_documents(records: list[dict], config: dict):
    """Unir hosts y copias ANTES del split, con representantes deterministas.

    MinHash de 16 permutaciones y cuatro bandas propone pares; Jaccard sobre
    hasta 2048 hashes de shingles de cinco palabras verifica similitud >=0,85.
    Es una aproximación con falsos negativos posibles, no deduplicación global.
    Los hosts se usan completos (sin asumir una lista de sufijos públicos).
    """
    parents={r['host']:r['host'] for r in records}
    def find(a):
        while parents[a]!=a:parents[a]=parents[parents[a]];a=parents[a]
        return a
    def union(a,b):
        a,b=sorted((find(a),find(b)));parents[b]=a
    rng=np.random.default_rng(config['seed'])
    coefficients=rng.integers(1,2**32,size=(config['minhash_permutations'],2),dtype=np.uint64)
    exact={};buckets=defaultdict(list);features=[];kept=[];counts=Counter()
    width=config['minhash_permutations']//config['minhash_bands']
    for record in sorted(records,key=lambda r:r['id']):
        words=re.findall(r'\w+',record['texts']['en'].casefold())
        normalized=' '.join(words)
        digest=hashlib.sha256(normalized.encode()).hexdigest()
        if digest in exact:
            union(record['host'],exact[digest]);counts['exact_duplicates']+=1;continue
        exact[digest]=record['host']
        shingles={int.from_bytes(hashlib.blake2b(' '.join(words[i:i+5]).encode(),digest_size=8).digest(),'big') for i in range(max(0,len(words)-4))}
        sample=set(sorted(shingles)[:config['max_shingles']])
        if not sample:
            counts['too_few_words']+=1;continue
        values=np.array(sorted(sample),dtype=np.uint64)
        # Overflow uint64 deliberado: familia determinista de hashes, no hash() de Python.
        with np.errstate(over='ignore'):
            mins=np.min(coefficients[:,0,None]*values[None,:]+coefficients[:,1,None],axis=1)
        keys=[(i,tuple(int(x) for x in mins[i*width:(i+1)*width])) for i in range(config['minhash_bands'])]
        candidates={j for key in keys for j in buckets[key]}
        duplicate=False
        for j in sorted(candidates):
            other=features[j]
            if len(sample&other)/len(sample|other)>=config['near_jaccard']:
                union(record['host'],kept[j]['host']);duplicate=True
        if duplicate:
            counts['near_duplicates']+=1;continue
        index=len(kept);kept.append(record);features.append(sample)
        for key in keys:buckets[key].append(index)
    result=[{**r,'group':find(r['host'])} for r in kept]
    return result,dict(counts)


def prepare(root: Path, config: dict) -> dict:
    """Preparar train/desarrollos sin abrir ni generar una partición de test."""
    root=Path(root);folder=root/config['root'];manifest_path=folder/'manifest.json'
    if sum(config['split_percentages'].values())!=100 or set(config['split_percentages'])!=set(config['split_bytes']):
        raise ValueError('Las cuotas de splits deben sumar 100 y coincidir con sus presupuestos')
    if manifest_path.exists():
        saved=json.loads(manifest_path.read_text())
        if saved['config']!=config:raise ValueError('Cambió el protocolo: usar otro corpus')
        for name,entry in saved['splits'].items():
            if sha(folder/(name+'.jsonl'))!=entry['sha256']:raise ValueError('Cambió un split preparado')
        for entry in saved['downloads']['sources']:
            if sha(folder/'raw'/(entry['name']+'.gz.prefix'))!=entry['sha256']:raise ValueError('Cambió un prefijo fuente')
        return saved
    receipts=[];records=[];diagnostics=Counter()
    for source in config['sources']:
        path=folder/'raw'/(source['name']+'.gz.prefix')
        receipt=json.loads(path.with_suffix('.receipt.json').read_text())
        if sha(path)!=receipt['sha256']:raise ValueError('Prefijo fuente corrupto')
        receipts.append(receipt)
        decoder=zlib.decompressobj(16+zlib.MAX_WBITS)
        raw=decoder.decompress(path.read_bytes(),config['max_decompressed_bytes_per_source'])
        if decoder.unconsumed_tail:raise ValueError('El prefijo excede el límite de descompresión')
        # Se descarta solo la última línea incompleta; no se corta ningún documento.
        lines=raw.rsplit(b'\n',1)[0].splitlines()
        for line in lines:
            row=json.loads(line);diagnostics['documents_scanned']+=1
            text=row['text'];size=len(text.encode('utf-8'))
            if not config['min_document_bytes']<=size<=config['max_document_bytes']:
                diagnostics['documents_outside_size_bounds']+=1;continue
            try:
                host=(urlsplit(row.get('metadata',{}).get('url','')).hostname or '').lower().removeprefix('www.')
            except ValueError:
                diagnostics['documents_with_invalid_url']+=1;continue
            if not host:
                diagnostics['documents_without_host']+=1;continue
            records.append({'id':hashlib.sha256(text.encode()).hexdigest(),'source_id':str(row['id']),
                            'source':source['name'],'host':host,'texts':{'en':text}})
        print(source['name'],'documentos candidatos acumulados:',len(records),flush=True)
    grouped,dedup=cluster_documents(records,config)
    pools={name:[] for name in config['split_bytes']}
    for row in grouped:
        bucket=int(signature([config['seed'],row['group']])[:8],16)%100
        train_cut=config['split_percentages']['train']
        signal_cut=train_cut+config['split_percentages']['signal_dev']
        name='train' if bucket<train_cut else ('signal_dev' if bucket<signal_cut else 'model_dev')
        pools[name].append(row)
    splits={};members={}
    for name,pool in pools.items():
        total=0;selected=[]
        for row in sorted(pool,key=lambda r:signature([config['seed'],r['id']])):
            size=len(row['texts']['en'].encode())
            if total+size<=config['split_bytes'][name]:selected.append(row);total+=size
        if total<config['split_bytes'][name]*.95:
            raise ValueError(f'{name}: solo {total} bytes para {config["split_bytes"][name]}; ampliar prefijos con otra configuración')
        target=folder/(name+'.jsonl')
        target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
        members[name]={r['group'] for r in selected}
        splits[name]={'sha256':sha(target),'bytes':{'en':total},'fragments':len(selected),
                      'groups':sorted(members[name]),'sources':dict(Counter(r['source'] for r in selected))}
    names=list(members)
    if any(members[a]&members[b] for i,a in enumerate(names) for b in names[i+1:]):raise AssertionError('Grupos compartidos entre splits')
    manifest={'corpus':'Dolma','config':config,'splits':splits,
              'downloads':{'sources':receipts,'compressed_bytes':sum(r['bytes'] for r in receipts)},
              'diagnostics':{**diagnostics,**dedup,'retained_before_split':len(grouped)},
              'grouping':'host completo y componentes de copias detectadas antes del split; MinHash aproximado',
              'reserved_sources':config['reserved_sources'],'test_status':'no descargado ni abierto; fuentes candidatas requieren auditoría cruzada'}
    write_json(manifest_path,manifest)
    return manifest
