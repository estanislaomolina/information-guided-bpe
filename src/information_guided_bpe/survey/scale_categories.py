"""Categorías y ejemplos sobre pérdidas existentes del piloto Dolma.

No entrena ni reevalúa modelos. Mantiene etiquetas de bytes comunes y una
referencia fija de rareza para todas las exposiciones neuronales. El flujo de
ventanas original se conserva; atribuir bits proporcionalmente a bytes es una
convención descriptiva, no una probabilidad observada de cada byte.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import platform
import time

import numpy as np

from . import bootstrap, categories, scale, scale_run, tidy, token_losses, tokenizers
from .category_diagnostics import CATEGORIES, _sha, _write, choose_examples, fingerprint
from .io import read_documents
from .pretokenization import pretokenize


def validate_config(config):
    """Restringir este diagnóstico a pérdidas existentes de desarrollo."""
    if config['kind'] != 'scale_existing' or config['split'] != 'model_dev':
        raise ValueError('Este diagnóstico solo admite pérdidas existentes de model_dev')
    if config['label_scheme'] != 'gpt2' or config['rare_max_count'] < 0:
        raise ValueError('Etiquetas comunes gpt2 y frecuencia no negativa')
    if config['examples']['neutral_bpb'] < 0 or config['examples']['max_span_bytes'] < 1:
        raise ValueError('Tolerancia no negativa y límite de fragmento positivo')
    if config['bootstrap']['replicates'] < 100 or config['bootstrap']['confidence'] != .95:
        raise ValueError('Al menos 100 réplicas e intervalo 95%')


def _runs(root, config):
    run_config = json.loads((root / config['scale_config']).read_text())
    expected = {scale_run.cell_id(c): c for c in scale.expand_grids(run_config) if c['grid'] != 'diagonal'}
    paths = sorted((root / run_config['output_root']).glob('*/result.json'))
    if {p.parent.name for p in paths} != set(expected):
        raise ValueError('La colección de corridas está incompleta o contiene celdas adicionales')
    runs = []
    for p in paths:
        result = json.loads(p.read_text())
        if result['synthetic'] or result['cell'] != expected[p.parent.name]:
            raise ValueError('Identidad de corrida incompatible o sintética')
        runs.append((p.parent, result))
    return run_config, runs


def freeze(root: Path, config: dict):
    """Congelar hashes de pérdidas, tokenizadores, datos y código antes de agregar."""
    root = Path(root)
    validate_config(config)
    run_config, runs = _runs(root, config)
    files = {root / config['scale_config'], root / config['rare_train_path'],
             root / run_config['train_path'], root / run_config['dev_path']}
    for path, result in runs:
        files.update(path / name for name in ['result.json', 'doc_bits.npz', 'token_losses.npz'])
        cell = result['cell']
        files.add(root / run_config['tokenizer_dir'] / f"{cell['rule']}_{cell['vocab_size']}.json")
    inputs = {str(p.relative_to(root)): _sha(p) for p in sorted(files)}
    # No se cargan pesos: la correspondencia con checkpoints fue auditada en 18.
    for path, result in runs:
        cell, provenance = result['cell'], result['provenance']
        for key, p in [('train', root / run_config['train_path']), ('dev', root / run_config['dev_path']),
                       ('tokenizer', root / run_config['tokenizer_dir'] / f"{cell['rule']}_{cell['vocab_size']}.json")]:
            if inputs[str(p.relative_to(root))] != provenance['inputs'][key]:
                raise ValueError('La entrada no corresponde a la corrida: ' + key)
        for name, digest in provenance['code'].items():
            if _sha(root / 'src/information_guided_bpe' / name) != digest:
                raise ValueError('Cambió el código del entrenamiento: ' + name)
        signature = scale_run.fingerprint(dict(cell=cell, config={k:v for k,v in run_config.items() if k!='output_root'},
                                              backend='torch', provenance=provenance))
        if signature != result['signature']:
            raise ValueError('Firma de corrida incompatible')
    names = ['scale_categories.py', 'category_diagnostics.py', 'categories.py', 'bootstrap.py',
             'pretokenization.py', 'token_losses.py', 'tokenizers.py', 'scale_run.py', 'scale.py', 'io.py', 'tidy.py']
    protocol = dict(config=config, inputs=inputs,
                    code={name:_sha(root / 'src/information_guided_bpe/survey' / name) for name in names},
                    environment={'python':platform.python_version(), 'numpy':np.__version__})
    protocol['sha256'] = fingerprint(protocol)
    output = root / config['output_root'] / 'protocol.json'
    if output.exists() and json.loads(output.read_text()) != protocol:
        raise ValueError('Cambió el protocolo, los datos o el código: usar otro output_root')
    if not output.exists():
        _write(output, protocol)
    return protocol


def _documents(root, config, run_config):
    train, groups = read_documents(root / config['rare_train_path'], 'en')
    train, _, exposure = scale_run.take_bytes(train, groups, config['rare_train_max_bytes'])
    counts = Counter(part for text in train for part in pretokenize(text, config['label_scheme']))
    docs, groups = read_documents(root / run_config['dev_path'], 'en')
    detectors = {'numbers': categories.numbers,
                 'rare_types': categories.rare_types(counts, config['rare_max_count'], config['label_scheme'])}
    labels = [categories.label_bytes(text, detectors) for text in docs]
    sizes = np.array([[len(a), *np.bincount(a, minlength=3)] for a in labels], dtype=np.int64)
    identities = [_sha_text(t) for t in docs]
    return docs, np.asarray(groups, dtype=str), identities, labels, sizes, exposure


def _sha_text(text):
    import hashlib
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def aggregate_documents(records, labels):
    """Misma atribución que en 19, con cortes ordenados para no recorrer T×D."""
    token_losses.check_records(records, [len(label) for label in labels])
    cuts = np.searchsorted(records['doc'], np.arange(len(labels)+1))
    bits = np.zeros((len(labels), len(CATEGORIES)))
    for d, label in enumerate(labels):
        lo, hi = cuts[d:d+2]
        start, end = records['byte_start'][lo:hi], records['byte_end'][lo:hi]
        loss = records['loss_bits'][lo:hi]
        bits[d, 0] = loss.sum()
        for k in range(3):
            prefix = np.r_[0, np.cumsum(label == k)]
            bits[d, k+1] = np.sum(loss * (prefix[end]-prefix[start])/(end-start))
    np.testing.assert_allclose(bits[:, 0], bits[:, 1:].sum(axis=1), rtol=1e-12, atol=1e-10)
    return bits


def extract(root: Path, config: dict, progress=print):
    """Agregar las 42 exportaciones existentes, sin inferencia ni modificación."""
    root = Path(root)
    protocol = freeze(root, config)
    run_config, runs = _runs(root, config)
    output = root / config['output_root']
    cached = output / 'documents.npz'
    if cached.exists():
        receipt = json.loads((output / 'extraction.json').read_text())
        if _sha(cached) != receipt['documents_sha256']:
            raise ValueError('Agregados alterados después de la extracción')
        with np.load(cached, allow_pickle=False) as data:
            if data['protocol_sha256'].item() != protocol['sha256']:
                raise ValueError('Agregados incompatibles con el protocolo')
        return {'protocol_sha256':protocol['sha256'], 'evaluations':len(runs), 'reused':len(runs)}
    started = time.perf_counter()
    docs, groups, identities, labels, sizes, exposure = _documents(root, config, run_config)
    raw = [t.encode('utf-8') for t in docs]
    conditions = sorted({(r['cell']['vocab_size'],r['cell']['data_multiplier']) for _,r in runs})
    all_bits = np.zeros((len(conditions), 2, 3, len(docs), len(CATEGORIES)))
    for path, result in runs:
        c = result['cell']
        records, _ = token_losses.load_records(path / 'token_losses.npz')
        if not np.isfinite(records['loss_bits']).all() or (records['loss_bits'] < 0).any():
            raise ValueError('Pérdidas inválidas')
        bits = aggregate_documents(records, labels)
        tk = tokenizers.load_tokenizer(root / run_config['tokenizer_dir'] / f"{c['rule']}_{c['vocab_size']}.json")
        lengths = np.array([len(p) for p in tk.vocabulary])
        np.testing.assert_array_equal(lengths[records['token_id']], records['byte_end']-records['byte_start'])
        cuts = np.searchsorted(records['doc'], np.arange(len(docs)+1))
        for d in range(len(docs)):
            if b''.join(tk.vocabulary[i] for i in records['token_id'][cuts[d]:cuts[d+1]]) != raw[d]:
                raise ValueError('Las piezas no reconstruyen los bytes del documento')
        with np.load(path / 'doc_bits.npz', allow_pickle=False) as stored:
            np.testing.assert_allclose(bits[:,0], stored['bits'], rtol=1e-12)
            np.testing.assert_array_equal(stored['bytes'], sizes[:,0])
            np.testing.assert_array_equal(stored['group'], groups)
        np.testing.assert_allclose(bits[:,0].sum()/sizes[:,0].sum(), result['metrics']['bpb'], rtol=1e-12)
        assert len(records['loss_bits']) == result['metrics']['tokens']
        all_bits[conditions.index((c['vocab_size'],c['data_multiplier'])),
                 ['bpe','information'].index(c['rule']), c['model_seed']] = bits
        progress(path.name + ': bytes, piezas, categorías y BPB verificados')
    np.savez_compressed(cached, bits=all_bits, bytes=sizes, groups=groups,
                        document_id=np.asarray(identities), conditions=np.asarray(conditions),
                        protocol_sha256=np.array(protocol['sha256']))
    summary = {'protocol_sha256':protocol['sha256'], 'evaluations':len(runs), 'reused':0,
               'seconds':time.perf_counter()-started, 'rare_train_bytes':exposure,
               'documents_sha256':_sha(cached),
               'category_bytes':dict(zip(CATEGORIES, sizes.sum(axis=0).tolist()))}
    _write(output / 'extraction.json', summary)
    return summary


def contrast(info, base, sizes, groups, config, condition):
    """IC cruzado por grupos agregados y semillas, sin decidir significación."""
    rows = []
    for k, category in enumerate(CATEGORIES):
        keep = sizes[:,k] > 0
        if not keep.any():
            rows.append(dict(**condition, category=category, bytes=0, delta_bpb=None))
            continue
        a, b = info[:,keep,k], base[:,keep,k]
        _, inverse = np.unique(groups[keep], return_inverse=True)
        ag = np.stack([np.bincount(inverse, weights=s) for s in a])
        bg = np.stack([np.bincount(inverse, weights=s) for s in b])
        assessed = bootstrap.assess_ratio(ag, bg, unit='grupo', **config['bootstrap'])
        nbytes = int(sizes[keep,k].sum())
        per_seed_delta = (a.sum(axis=1)-b.sum(axis=1))/nbytes
        doc_delta = (a.mean(axis=0)-b.mean(axis=0))/sizes[keep,k]
        tolerance = config['examples']['neutral_bpb']
        rows.append(dict(**condition, category=category, bytes=nbytes, documents=int(keep.sum()),
                         groups=ag.shape[1], base_bpb=float(b.mean(axis=0).sum()/nbytes),
                         info_bpb=float(a.mean(axis=0).sum()/nbytes), delta_bpb=float(per_seed_delta.mean()),
                         contribution_bpb=float((a-b).sum()/len(a)/sizes[:,0].sum()),
                         ratio=assessed['ratio'], lower=assessed['conservative']['lower'],
                         upper=assessed['conservative']['upper'], seed_deltas=per_seed_delta.tolist(),
                         seeds_improved=int((per_seed_delta < 0).sum()),
                         documents_improved=int((doc_delta < -tolerance).sum()),
                         documents_worsened=int((doc_delta > tolerance).sum()),
                         documents_neutral=int((abs(doc_delta) <= tolerance).sum()),
                         document_delta_quantiles=np.quantile(doc_delta,[.1,.5,.9]).tolist(),
                         warnings=assessed['warnings']))
    return rows


def _examples(root, config, run_config, runs, condition, info, base, sizes, identities, labels, docs):
    delta = (info[:,:,0].mean(axis=0)-base[:,:,0].mean(axis=0))/sizes[:,0]
    chosen = choose_examples(delta, identities, tolerance=config['examples']['neutral_bpb'],
                             seed=config['examples']['selection_seed'])
    output = []
    for choice in chosen:
        d = choice['doc']
        item = dict(**condition, **choice, fragments=[])
        if d is not None:
            raw = docs[d].encode('utf-8')
            item.update(document_id=identities[d], delta_bpb=float(delta[d]),
                        seed_deltas=((info[:,d,0]-base[:,d,0])/sizes[d,0]).tolist())
            spans = []
            start = 0
            for part in pretokenize(docs[d], config['label_scheme']):
                end = start+len(part)
                label = labels[d][start:end]
                cuts = np.r_[0, np.flatnonzero(np.diff(label))+1, len(label)]
                for lo,hi in zip(cuts[:-1],cuts[1:]):
                    if 0 < hi-lo <= config['examples']['max_span_bytes'] and part[lo:hi].strip():
                        spans.append((int(start+lo),int(start+hi),int(label[lo])))
                start = end
            for k, name in enumerate(CATEGORIES[1:]):
                candidates = [s for s in spans if s[2]==k]
                if not candidates:
                    continue
                lo, hi, _ = min(candidates, key=lambda s:fingerprint([config['examples']['selection_seed'],identities[d],name,s[0]]))
                radius = config['examples']['context_bytes']
                item['fragments'].append(dict(category=name, byte_start=lo, byte_end=hi,
                                             text=raw[lo:hi].decode('utf-8'),
                                             context=raw[max(0,lo-radius):hi+radius].decode('utf-8',errors='replace'),
                                             variants={rule:{'bpb_per_seed':[None]*3} for rule in ['bpe','information']}))
        output.append(item)
    for path, result in runs:
        c = result['cell']
        if (c['vocab_size'],c['data_multiplier']) != (condition['vocab_size'],condition['data_multiplier']):
            continue
        records, _ = token_losses.load_records(path/'token_losses.npz')
        tk = tokenizers.load_tokenizer(root / run_config['tokenizer_dir'] / f"{c['rule']}_{c['vocab_size']}.json")
        for item in output:
            if item['doc'] is None:
                continue
            d = item['doc']
            lo,hi = np.searchsorted(records['doc'], [d,d+1])
            start,end,loss = (records[key][lo:hi] for key in ['byte_start','byte_end','loss_bits'])
            for fragment in item['fragments']:
                left,right = fragment['byte_start'],fragment['byte_end']
                mask = (start<right)&(end>left)
                overlap = np.minimum(end[mask],right)-np.maximum(start[mask],left)
                entry = fragment['variants'][c['rule']]
                entry['bpb_per_seed'][c['model_seed']] = float(np.sum(loss[mask]*overlap/(end[mask]-start[mask]))/(right-left))
                if c['model_seed']==0:
                    entry['pieces_hex'] = [tk.vocabulary[i].hex() for i in records['token_id'][lo:hi][mask]]
                    entry['piece_ranges'] = np.stack([start[mask],end[mask]],axis=1).tolist()
                    entry['window_positions'] = records['window_position'][lo:hi][mask].tolist()
    return output


def analyze(root: Path, config: dict, progress=print):
    """Comparaciones y ejemplos locales desde agregados firmados; no inferencia."""
    root = Path(root)
    protocol = freeze(root, config)
    run_config, runs = _runs(root, config)
    output = root / config['output_root']
    receipt = json.loads((output / 'extraction.json').read_text())
    if _sha(output / 'documents.npz') != receipt['documents_sha256']:
        raise ValueError('Agregados alterados después de la extracción')
    with np.load(output/'documents.npz', allow_pickle=False) as data:
        if data['protocol_sha256'].item()!=protocol['sha256']:
            raise ValueError('Agregados incompatibles')
        bits,sizes,groups,identities,conditions = (data[k] for k in ['bits','bytes','groups','document_id','conditions'])
    docs, expected_groups, expected_ids, labels, expected_sizes, _ = _documents(root, config, run_config)
    np.testing.assert_array_equal(sizes,expected_sizes)
    np.testing.assert_array_equal(groups,expected_groups)
    np.testing.assert_array_equal(identities,expected_ids)
    comparisons, examples, tidy_rows = [], [], []
    for index,(vocab,multiplier) in enumerate(conditions):
        condition = {'vocab_size':int(vocab),'data_multiplier':int(multiplier)}
        base,info = bits[index]
        comparisons += contrast(info,base,sizes,groups,config,condition)
        examples += _examples(root,config,run_config,runs,condition,info,base,sizes,identities,labels,docs)
        for rule,values in [('bpe',base),('information',info)]:
            exposure = next(r['train_bytes_actual'] for _,r in runs if r['cell']['vocab_size']==vocab
                            and r['cell']['data_multiplier']==multiplier)
            for seed in range(3):
                for k,name in enumerate(CATEGORIES):
                    nbytes = int(sizes[:,k].sum())
                    if not nbytes:
                        continue
                    for metric,value in [('bits',values[seed,:,k].sum()),('bytes',nbytes),('bpb',values[seed,:,k].sum()/nbytes)]:
                        tidy_rows.append(tidy.make_row(source='real',experiment=run_config['name'],corpus='Dolma',language='en',
                                                       variant=rule,tokenizer_seed=None,vocab_size=int(vocab),pretokenization='gpt2',
                                                       model_size='xs',data_bytes=exposure,model_seed=seed,cohort='category_diagnostics',
                                                       level='model',split=config['split'],group=tidy.ALL,metric=metric+'@'+name,value=float(value)))
        progress(f'{vocab} ×{multiplier}: categorías y ejemplos completados')
    tidy.write_tidy(output/'categories_tidy.csv',tidy_rows)
    result = {'protocol_sha256':protocol['sha256'], 'intervals':'exploratorios; sin ajuste por multiplicidad',
              'comparisons':comparisons, 'example_documents':sum(e['doc'] is not None for e in examples),
              'example_fragments':sum(len(e['fragments']) for e in examples), 'tidy_rows':len(tidy_rows)}
    _write(output/'analysis.json',result)
    _write(output/'examples_local.json',examples)
    return result
