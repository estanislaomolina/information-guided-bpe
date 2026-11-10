"""Auditar un barrido real transferido y contrastar reglas sin volver a entrenar.

Las grillas son rutas de ejecución, no condiciones científicas: smoke y
vocab_sweep comparten la condición de 512 piezas. Se emparejan semillas y
grupos sobre los mismos documentos. Los intervalos son exploratorios de
desarrollo, sin corrección por comparar varias condiciones.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import bootstrap, scale, scale_run, token_losses
from .io import read_documents


def audit(root: Path, config: dict, *, replicates: int = 10000) -> dict:
    """Exigir la grilla completa salvo la diagonal, verificar archivos y calcular IC.

    Comprueba firmas declaradas y hashes contra entradas/código locales; los
    checkpoints se verifican por hash sin cargar ni ejecutar su contenido.
    Reconstruye BPB, CV y totales desde las pérdidas por token y exige igualdad
    de bytes, documentos y grupos con el desarrollo identificado por su hash.
    """
    root = Path(root)
    digest_cache = {}

    def digest(path):
        path = Path(path)
        if path not in digest_cache:
            digest_cache[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        return digest_cache[path]

    docs, groups = read_documents(root / config['dev_path'], config['language'])
    sizes = np.array([len(t.encode('utf-8')) for t in docs])
    groups = np.array([str(g) for g in groups])
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    expected = [c for c in scale.expand_grids(config) if c['grid'] != 'diagonal']
    expected_by_id = {scale_run.cell_id(c): c for c in expected}
    paths = sorted((root / config['output_root']).glob('*/result.json'))
    if {p.parent.name for p in paths} != set(expected_by_id):
        raise ValueError('El conjunto de corridas no coincide con las  grillas esperadas sin diagonal')
    results, matrices, receipts = [], {}, []
    for path in paths:
        r = json.loads(path.read_text())
        c, provenance = r['cell'], r['provenance']
        if r['synthetic'] or c != expected_by_id[path.parent.name]:
            raise ValueError(f'{path.parent.name}: celda sintética o identidad incompatible')
        run_config = {k: config[k] for k in sorted(config) if k != 'output_root'}
        signature = scale_run.fingerprint(dict(cell=c, config=run_config, backend='torch', provenance=provenance))
        assert signature == r['signature'], 'Firma de configuración incompatible'
        for name, filename in [('train', config['train_path']), ('dev', config['dev_path']),
                               ('tokenizer', f"{config['tokenizer_dir']}/{c['rule']}_{c['vocab_size']}.json")]:
            assert digest(root / filename) == provenance['inputs'][name], f'Hash de {name} incompatible'
        for name, sha in provenance['code'].items():
            assert digest(root / 'src/information_guided_bpe' / name) == sha, f'Código distinto: {name}'
        assert digest(path.parent / 'model.pt') == r['train']['checkpoint_sha256'], 'Checkpoint alterado'
        assert r['model'] == scale.MODEL_LADDER[c['model']]
        assert r['train_bytes_actual'] == r['train']['train_bytes']
        assert r['train']['device'] == 'cuda'
        with np.load(path.parent / 'doc_bits.npz', allow_pickle=False) as stored:
            bits = stored['bits']
            np.testing.assert_array_equal(stored['bytes'], sizes)
            np.testing.assert_array_equal(stored['group'], groups)
        records, _ = token_losses.load_records(path.parent / 'token_losses.npz')
        token_losses.check_records(records, sizes.tolist())
        actual_bits, _ = bootstrap.per_document_bits(records, len(docs))
        np.testing.assert_allclose(actual_bits, bits, rtol=1e-12)
        assert np.isfinite(records['loss_bits']).all() and (records['loss_bits'] >= 0).all()
        assert len(records['loss_bits']) == r['metrics']['tokens']
        assert int(sizes.sum()) == r['metrics']['bytes'] and len(docs) == r['dev_documents']
        np.testing.assert_allclose(bits.sum() / sizes.sum(), r['metrics']['bpb'], rtol=1e-12)
        np.testing.assert_allclose(token_losses.loss_cv(records), r['metrics']['loss_cv'], rtol=1e-12)
        key = (c['vocab_size'], c['data_multiplier'], c['rule'], c['model_seed'])
        assert key not in matrices, 'Condición duplicada'
        matrices[key] = np.bincount(inverse, weights=bits)
        receipts.append({'cell': path.parent.name, 'result_sha256': digest(path),
                         'doc_bits_sha256': digest(path.parent / 'doc_bits.npz'),
                         'token_losses_sha256': digest(path.parent / 'token_losses.npz')})
        results.append(r)
    contrasts = []
    for vocab, multiplier in sorted({k[:2] for k in matrices}):
        selected = [r for r in results if (r['cell']['vocab_size'], r['cell']['data_multiplier']) == (vocab, multiplier)]
        by_rule = {rule: [next(r for r in selected if r['cell']['rule'] == rule and r['cell']['model_seed'] == seed)
                          for seed in [0, 1, 2]] for rule in ['bpe', 'information']}
        base = np.stack([matrices[vocab, multiplier, 'bpe', s] for s in [0, 1, 2]])
        variant = np.stack([matrices[vocab, multiplier, 'information', s] for s in [0, 1, 2]])
        interval = bootstrap.assess_ratio(variant, base, unit='grupo', replicates=replicates, seed=20261109)
        contrasts.append({'vocab_size': vocab, 'data_multiplier': multiplier, 'interval': interval,
                          'mean_bpb': {rule: float(np.mean([r['metrics']['bpb'] for r in rs])) for rule, rs in by_rule.items()},
                          'tokens_ratio': by_rule['information'][0]['metrics']['tokens'] / by_rule['bpe'][0]['metrics']['tokens'],
                          'mean_loss_cv': {rule: float(np.mean([r['metrics']['loss_cv'] for r in rs])) for rule, rs in by_rule.items()}})
    return {'runs': len(results), 'documents': len(docs), 'groups': len(unique_groups),
            'dev_bytes': int(sizes.sum()), 'contrasts': contrasts, 'receipts': receipts,
            'train_seconds': sum(r['train']['train_seconds'] for r in results),
            'wall_seconds': sum(r['wall_seconds'] for r in results),
            'peak_memory_bytes': max(r['train']['peak_memory_bytes'] for r in results)}
