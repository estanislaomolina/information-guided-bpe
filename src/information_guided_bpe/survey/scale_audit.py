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

from . import bootstrap, scale, scale_run, token_losses
from .io import read_documents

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
        receipts.append({'cell': path.parent.name, 'result_sha256': digest(path),
                         'doc_bits_sha256': digest(path.parent / 'doc_bits.npz'),
                         'token_losses_sha256': digest(path.parent / 'token_losses.npz')})
        results.append(r)
    run_of = {(*condition(r['cell']), r['cell']['rule'], r['cell']['model_seed']): r for r in results}
    reference, variant = spec['reference'], spec['variant']
    contrasts, controls = [], []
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
    return {'runs': len(results), 'documents': len(docs), 'groups': len(unique_groups),
            'dev_bytes': int(sizes.sum()), 'contrasts': contrasts, 'controls': controls, 'receipts': receipts,
            'matrix': {**spec, 'complete': spec['conditions'] is None},
            'train_seconds': sum(r['train']['train_seconds'] for r in results),
            'wall_seconds': sum(r['wall_seconds'] for r in results),
            'peak_memory_bytes': max((p for p in peaks if p is not None), default=None)}
