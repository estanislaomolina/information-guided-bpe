"""Auditar un barrido real transferido y contrastar reglas sin volver a entrenar.

Las grillas son rutas de ejecución, no condiciones científicas: smoke y
vocab_sweep comparten la condición de 512 piezas. Se emparejan semillas y
grupos sobre los mismos documentos. Los intervalos son exploratorios de
desarrollo, sin corrección por comparar varias condiciones.

Matriz auditada (#13). La clave opcional `audit` de la configuración la declara:

    {"grids": ["main"], "reference": "bpe", "variant": "information",
     "controls": ["bpe_a", "dispersion"], "conditions": null}

Sin esa clave se conserva la auditoría del piloto: todas las grillas salvo la
diagonal, información contra BPE y ningún control. El único contraste con
intervalo es `variant` contra `reference`, con semillas emparejadas; los
controles se informan de forma descriptiva (una semilla no permite separar la
variación entre semillas de la de documentos). Una regla presente en las
corridas que no figure en la declaración es un error, no se ignora.
`conditions` restringe la auditoría a condiciones (vocabulario, modelo, datos)
declaradas, por ejemplo las que tienen artefactos locales; el resultado queda
marcado como incompleto. `audit` es una clave operativa: no altera las firmas.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import bootstrap, scale, scale_run, token_losses, tokenizers
from .io import iter_documents, read_documents

PILOT_AUDIT = {"grids": None, "reference": "bpe", "variant": "information", "controls": [], "conditions": None}


def audit_spec(config: dict) -> dict:
    """Declaración de la matriz auditada, con los valores del piloto por omisión."""
    spec = {**PILOT_AUDIT, **config.get("audit", {})}
    unknown = set(spec) - set(PILOT_AUDIT)
    if unknown:
        raise ValueError(f"Claves de auditoría desconocidas: {sorted(unknown)}")
    if spec["grids"] is None:
        spec["grids"] = [g["name"] for g in config["grids"] if g["name"] != "diagonal"]
    rules = [spec["reference"], spec["variant"], *spec["controls"]]
    if len(set(rules)) != len(rules):
        raise ValueError("Referencia, variante y controles deben ser reglas distintas")
    return spec


def condition(cell: dict) -> tuple:
    return cell["vocab_size"], cell["model"], cell["data_multiplier"]


def audit_comparison(root, config, result, folder, sizes, digest, plan_cache):
    """Verificar corte, procedencia y pérdidas sin cargar el checkpoint.

    El presupuesto se reconstruye desde los flujos y BPE antes de contrastar
    el recibo. La fila tiene que ser el PRIMER batch que alcanza el objetivo;
    no basta con encontrar algún checkpoint posterior de buen desempeño.
    """
    enabled = scale_run.comparison_spec(config)
    saved = result['train'].get('compute_comparison')
    if enabled is None:
        if saved is not None:
            raise ValueError('Evidencia de cómputo sin política declarada')
        return None
    if saved is None:
        raise ValueError('Falta evidencia de comparación a igual cómputo')
    cell, inputs = result['cell'], result['provenance']['inputs']
    reference_path = root / config['tokenizer_dir'] / f"bpe_{cell['vocab_size']}.json"
    assert digest(reference_path) == inputs['reference_tokenizer'], 'BPE de referencia alterado'
    key = (*condition(cell), cell['rule'])
    info = result['train']['train_stream']
    stream_path = root / info['path']
    assert digest(stream_path) == info['sha256'], 'Flujo de train alterado'
    if key not in plan_cache:
        tokenizer = tokenizers.load_tokenizer(root / config['tokenizer_dir'] / f"{cell['rule']}_{cell['vocab_size']}.json")
        stream = tokenizers.open_stream(stream_path, {'format': tokenizers.STREAM_FORMAT,
                                                       'dtype': info['dtype'], 'tokens': info['tokens']})
        documents, used = scale_run.prefix_size(iter_documents(root / config['train_path'], config['language']),
                                                int(config['base_train_bytes'] * cell['data_multiplier']))
        plan = scale_run.compute_plan(cell, config, root, tokenizer, stream, inputs, documents, used)
        plan_cache[key] = plan, info['tokens']
    plan, train_tokens = plan_cache[key]
    assert info['tokens'] == train_tokens, 'Longitud de train distinta entre semillas'
    assert saved['plan'] == plan, 'Presupuesto de cómputo incompatible'
    assert result['train']['train_flops'] == plan['final_flops'], 'FLOPs finales incompatibles con el flujo'
    history_rows = [row for row in result['train']['history'] if row['compute_comparison']]
    reached = plan['final_flops'] >= plan['target_flops']
    expected_status = 'reached' if reached else 'not_reached'
    assert saved['status'] == expected_status, 'Estado de cómputo incompatible'
    if not reached:
        assert not history_rows and not folder.exists(), 'Artefactos de un corte que no se alcanzó'
        return None
    assert len(history_rows) == 1, 'Falta o se repite el corte de cómputo'
    receipt_path = folder / 'comparison.json'
    assert digest(receipt_path) == saved['receipt_sha256'], 'Recibo de cómputo alterado'
    receipt = json.loads(receipt_path.read_text())
    assert receipt['run_signature'] == result['signature'] and receipt['plan'] == plan, 'Recibo de otra corrida'
    row = receipt['row']
    assert row == history_rows[0], 'El corte no coincide con el historial'
    model = scale.MODEL_LADDER[cell['model']]
    rate = scale.flops_per_token(model, cell['vocab_size'])
    before = scale_run.positions_after_step(train_tokens, model['context'], config['batch_size'], row['step'] - 1) * rate
    at = scale_run.positions_after_step(train_tokens, model['context'], config['batch_size'], row['step']) * rate
    assert before < plan['target_flops'] <= at == row['train_flops'], 'No es el primer batch que alcanza BPE'
    assert receipt['overshoot_flops'] == saved['overshoot_flops'] == at - plan['target_flops']
    assert set(receipt['files']) == {'model.pt', 'token_losses.npz', 'doc_bits.npz'}
    for name, sha in receipt['files'].items():
        assert digest(folder / name) == sha, f'Artefacto de cómputo alterado: {name}'
    records, metadata = token_losses.load_records(folder / 'token_losses.npz')
    assert metadata['cell'] == scale_run.cell_id(cell) and metadata['policy'] == enabled['policy']
    token_losses.check_records(records, sizes.tolist())
    assert np.isfinite(records['loss_bits']).all() and (records['loss_bits'] >= 0).all()
    bits, _ = bootstrap.per_document_bits(records, len(sizes))
    with np.load(folder / 'doc_bits.npz', allow_pickle=False) as stored:
        np.testing.assert_allclose(stored['bits'], bits, rtol=1e-12)
    np.testing.assert_allclose(bits.sum() / sizes.sum(), receipt['bpb'], rtol=1e-12)
    np.testing.assert_allclose(receipt['bpb'], saved['bpb'], rtol=1e-12)
    np.testing.assert_allclose(receipt['bpb'], row['val_bpb'], rtol=1e-9)
    np.testing.assert_allclose(token_losses.loss_cv(records), receipt['loss_cv'], rtol=1e-12)
    return bits


def audit(root: Path, config: dict, *, replicates: int = 10000, code_root: Path | None = None) -> dict:
    """Exigir la matriz declarada completa, verificar archivos y calcular IC.

    Comprueba firmas declaradas y hashes contra entradas/código locales; los
    checkpoints se verifican por hash sin cargar ni ejecutar su contenido.
    Reconstruye BPB, CV y totales desde las pérdidas por token y exige igualdad
    de bytes, documentos y grupos con el desarrollo identificado por su hash.
    No admite corridas a medio terminar (`started.json` o estado de reanudación).

    `code_root`: raíz de un checkout con el código que produjo los resultados
    (por omisión, `root`). Permite auditar corridas históricas con esta
    auditoría sin aceptar código distinto del registrado en su procedencia.
    """
    root = Path(root)
    code_root = Path(code_root) if code_root is not None else root
    spec = audit_spec(config)
    digest_cache = {}

    def digest(path):
        path = Path(path)
        if path not in digest_cache:
            digest_cache[path] = scale_run.file_sha256(path)
        return digest_cache[path]

    docs, groups = read_documents(root / config['dev_path'], config['language'])
    if config.get('dev_max_bytes'):  # misma selección que `scale_run.run_cell`
        docs, groups, _ = scale_run.take_bytes(docs, groups, config['dev_max_bytes'])
    sizes = np.array([len(t.encode('utf-8')) for t in docs])
    groups = np.array([str(g) for g in groups])
    unique_groups, inverse = np.unique(groups, return_inverse=True)
    wanted = None if spec['conditions'] is None else {
        (c['vocab_size'], c['model'], c['data_multiplier']) for c in spec['conditions']}
    expected = [c for c in scale.expand_grids(config) if c['grid'] in spec['grids']
                and (wanted is None or condition(c) in wanted)]
    if not expected:
        raise ValueError('La declaración de auditoría no selecciona ninguna celda')
    declared = {spec['reference'], spec['variant'], *spec['controls']}
    undeclared = {c['rule'] for c in expected} - declared
    if undeclared:
        raise ValueError(f'Reglas sin papel declarado en la auditoría: {sorted(undeclared)}')
    expected_by_id = {scale_run.cell_id(c): c for c in expected}
    output = root / config['output_root']
    paths = sorted(output / name / 'result.json' for name in expected_by_id if (output / name / 'result.json').exists())
    missing = set(expected_by_id) - {p.parent.name for p in paths}
    if missing:
        raise ValueError(f'Faltan {len(missing)} corridas de la matriz declarada, p. ej. {sorted(missing)[0]}')
    if wanted is None:
        extra = {p.parent.name for p in output.glob('*/result.json')} - set(expected_by_id)
        if extra:
            raise ValueError(f'Hay corridas fuera de la matriz declarada, p. ej. {sorted(extra)[0]}')
    results, matrices, receipts = [], {}, []
    compute_matrices, plan_cache = {}, {}
    for path in paths:
        r = json.loads(path.read_text())
        c, provenance = r['cell'], r['provenance']
        if r['synthetic'] or c != expected_by_id[path.parent.name]:
            raise ValueError(f'{path.parent.name}: celda sintética o identidad incompatible')
        for leftover in ('started.json', scale_run.STATE_FILE):
            if (path.parent / leftover).exists():
                raise ValueError(f'{path.parent.name}: quedó {leftover}; la corrida no terminó limpia')
        signature = scale_run.fingerprint(dict(cell=c, config=scale_run.run_config(config), backend='torch',
                                                provenance=provenance))
        assert signature == r['signature'], 'Firma de configuración incompatible'
        for name, filename in [('train', config['train_path']), ('dev', config['dev_path']),
                               ('tokenizer', f"{config['tokenizer_dir']}/{c['rule']}_{c['vocab_size']}.json")]:
            assert digest(root / filename) == provenance['inputs'][name], f'Hash de {name} incompatible'
        for name, sha in provenance['code'].items():
            assert digest(code_root / 'src/information_guided_bpe' / name) == sha, f'Código distinto: {name}'
        assert digest(path.parent / 'model.pt') == r['train']['checkpoint_sha256'], 'Checkpoint alterado'
        assert r['model'] == scale.MODEL_LADDER[c['model']]
        assert r['train']['train_bytes'] == r['train_bytes_actual'] * config['epochs'], 'Exposición a bytes incompatible'
        assert r['train']['device'] == str(config['device']), 'Dispositivo distinto del declarado'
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
        key = (*condition(c), c['rule'], c['model_seed'])
        assert key not in matrices, 'Condición duplicada'
        matrices[key] = np.bincount(inverse, weights=bits)
        compute_bits = audit_comparison(root, config, r, path.parent / scale_run.COMPUTE_FOLDER,
                                        sizes, digest, plan_cache)
        if compute_bits is not None:
            compute_matrices[key] = np.bincount(inverse, weights=compute_bits)
        receipts.append({'cell': path.parent.name, 'result_sha256': digest(path),
                         'doc_bits_sha256': digest(path.parent / 'doc_bits.npz'),
                         'token_losses_sha256': digest(path.parent / 'token_losses.npz')})
        results.append(r)
    run_of = {(*condition(r['cell']), r['cell']['rule'], r['cell']['model_seed']): r for r in results}
    reference, variant = spec['reference'], spec['variant']
    contrasts, controls, compute_contrasts = [], [], []
    for vocab, model, multiplier in sorted({k[:3] for k in matrices}):
        seeds = {rule: sorted(k[4] for k in matrices if k[:4] == (vocab, model, multiplier, rule))
                 for rule in (reference, variant)}
        if seeds[reference] != seeds[variant] or not seeds[reference]:
            raise ValueError(f'{vocab}/{model}/×{multiplier}: semillas no emparejadas {seeds}')
        paired = seeds[reference]
        by_rule = {rule: [run_of[vocab, model, multiplier, rule, s] for s in paired] for rule in (reference, variant)}
        base = np.stack([matrices[vocab, model, multiplier, reference, s] for s in paired])
        varied = np.stack([matrices[vocab, model, multiplier, variant, s] for s in paired])
        interval = bootstrap.assess_ratio(varied, base, unit='grupo', replicates=replicates, seed=20261109)
        contrasts.append({'vocab_size': vocab, 'model': model, 'data_multiplier': multiplier, 'seeds': paired,
                          'interval': interval,
                          'mean_bpb': {rule: float(np.mean([r['metrics']['bpb'] for r in rs])) for rule, rs in by_rule.items()},
                          'tokens_ratio': by_rule[variant][0]['metrics']['tokens'] / by_rule[reference][0]['metrics']['tokens'],
                          'mean_loss_cv': {rule: float(np.mean([r['metrics']['loss_cv'] for r in rs])) for rule, rs in by_rule.items()}})
        if scale_run.comparison_spec(config) is not None:
            missing = [(rule, s) for rule in (reference, variant) for s in paired
                       if (vocab, model, multiplier, rule, s) not in compute_matrices]
            cut = {'vocab_size': vocab, 'model': model, 'data_multiplier': multiplier,
                   'seeds': paired, 'status': 'not_reached' if missing else 'reached',
                   'not_reached': [{'rule': rule, 'seed': s} for rule, s in missing]}
            if not missing:
                cut_base = np.stack([compute_matrices[vocab, model, multiplier, reference, s] for s in paired])
                cut_variant = np.stack([compute_matrices[vocab, model, multiplier, variant, s] for s in paired])
                cut['interval'] = bootstrap.assess_ratio(cut_variant, cut_base, unit='grupo',
                                                          replicates=replicates, seed=20261109)
            compute_contrasts.append(cut)
        for rule in spec['controls']:
            for (v, m, x, ru, seed), run in sorted(run_of.items()):
                if (v, m, x, ru) != (vocab, model, multiplier, rule):
                    continue
                if (vocab, model, multiplier, reference, seed) not in run_of:
                    raise ValueError(f'Control {rule} con semilla {seed} sin referencia de la misma semilla')
                ref = run_of[vocab, model, multiplier, reference, seed]
                controls.append({'vocab_size': vocab, 'model': model, 'data_multiplier': multiplier, 'rule': rule,
                                 'seed': seed, 'role': 'control exploratorio: descriptivo, sin intervalo',
                                 'bpb': run['metrics']['bpb'], 'reference_bpb_same_seed': ref['metrics']['bpb'],
                                 'bits_ratio_same_seed': float(matrices[v, m, x, ru, seed].sum()
                                                               / matrices[v, m, x, reference, seed].sum()),
                                 'tokens_ratio': run['metrics']['tokens'] / ref['metrics']['tokens'],
                                 'loss_cv': run['metrics']['loss_cv']})
    peaks = [r['train'].get('peak_memory_bytes') for r in results]
    report = {'runs': len(results), 'documents': len(docs), 'groups': len(unique_groups),
            'dev_bytes': int(sizes.sum()), 'contrasts': contrasts, 'controls': controls, 'receipts': receipts,
            'matrix': {**spec, 'complete': spec['conditions'] is None},
            'train_seconds': sum(r['train']['train_seconds'] for r in results),
            'wall_seconds': sum(r['wall_seconds'] for r in results),
            'peak_memory_bytes': max((p for p in peaks if p is not None), default=None)}
    if scale_run.comparison_spec(config) is not None:
        report['compute_contrasts'] = compute_contrasts
        report['compute_status'] = [{'cell': scale_run.cell_id(r['cell']),
                                     **r['train']['compute_comparison']} for r in results]
    return report
