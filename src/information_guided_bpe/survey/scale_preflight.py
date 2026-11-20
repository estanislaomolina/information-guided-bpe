"""Preflight de #13 con entradas finales, sin habilitar entrenamiento principal.

Reutiliza la auditoría interna de #30 únicamente si todos los archivos siguen
idénticos por hash. No abre reservas ni convierte una proyección de desarrollo
o una calibración histórica corta en recursos aprobados.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from . import dolma_disk, scale, tokenizers
from .io import document_exposure, read_documents_prefix
from .scale_run import file_sha256

RULES = ('bpe', 'information', 'bpe_a', 'dispersion')


def validate_spec(spec: dict) -> None:
    """Aceptar solo preparación del régimen único; los cierres siguen explícitos."""
    if spec.get('status') != 'preflight_only':
        raise ValueError('Esta configuración solo prepara el preflight')
    if spec.get('model') != 'xl' or spec.get('vocabulary_size') != 32768:
        raise ValueError('Conservar el régimen xl/32K del survey')
    for name in ('probe_train_max_bytes', 'probe_dev_max_bytes', 'epochs_proposed'):
        if type(spec.get(name)) is not int or spec[name] < 1:
            raise ValueError('Límite entero positivo: ' + name)
    if spec.get('pretokenization') != 'gpt2':
        raise ValueError('Conservar gpt2 y codificación común')
    for name in ('manifest_sha256', 'tokenizer_evidence_sha256'):
        digest = spec.get(name, '')
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('SHA-256 obligatorio: ' + name)
    if spec.get('historical_positions_per_second') is not None:
        rate = spec['historical_positions_per_second']
        if isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('Velocidad histórica finita positiva')
    if spec.get('main_launch_enabled') is not False:
        raise ValueError('El preflight no autoriza la matriz principal')


def main_matrix() -> list[dict]:
    """Ocho modelos previstos; construir esta lista no los ejecuta."""
    config = {'grids': [
        {'name': 'main', 'vocab_sizes': [32768], 'models': ['xl'],
         'data_multipliers': [1], 'rules': ['bpe', 'information'], 'seeds': [0, 1, 2]},
        {'name': 'controls', 'vocab_sizes': [32768], 'models': ['xl'],
         'data_multipliers': [1], 'rules': ['bpe_a', 'dispersion'], 'seeds': [0]},
    ]}
    return scale.expand_grids(config)


def _relative(root: Path, path: Path) -> str:
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def check_inputs(root: Path, spec: dict) -> dict:
    """Revalidar identidad de snapshot y los 14 artefactos, sin puntuar model_dev.

    La evidencia versionada de #30 es un ancla por hash. Se exige su auditoría
    interna completa y se rehashean los siete miembros antes de reutilizarla;
    no se repite la detección semántica de duplicados sobre archivos idénticos.
    Esto no certifica independencia respecto de reservas externas.
    """
    validate_spec(spec)
    root = Path(root)
    started = time.perf_counter()
    canonical = root / spec['corpus_manifest']
    folder = root / spec['corpus_root']
    evidence_path = root / spec['tokenizer_evidence']
    if file_sha256(canonical) != spec['manifest_sha256']:
        raise ValueError('Manifiesto publicado distinto del registrado')
    if file_sha256(folder / 'manifest.json') != spec['manifest_sha256']:
        raise ValueError('Manifiesto local incompatible')
    if file_sha256(evidence_path) != spec['tokenizer_evidence_sha256']:
        raise ValueError('Evidencia de tokenizadores distinta del registro')
    manifest = json.loads(canonical.read_text())
    evidence = json.loads(evidence_path.read_text())
    if evidence.get('status') != 'final_verified':
        raise ValueError('Exigir tokenizadores finales verificados de #30')
    if evidence['identity']['manifest_sha256'] != spec['manifest_sha256']:
        raise ValueError('Los tokenizadores corresponden a otro snapshot')
    for name in ('train', 'signal_dev'):
        if evidence['identity'][name + '_sha256'] != manifest['splits'][name]['sha256']:
            raise ValueError('Fuente incompatible: ' + name)
    audit = evidence['final_audit']
    if (any(audit[k] != 0 for k in ('exact_duplicates', 'shared_hosts', 'shared_groups'))
            or audit['test_audited'] is not False):
        raise ValueError('Auditoría interna incompatible con el alcance')
    for name, split in manifest['splits'].items():
        if audit['splits'][name] != {'bytes': split['bytes']['en'],
                                    'documents': split['fragments'], 'groups': split['group_count']}:
            raise ValueError('Conteos de auditoría incompatibles')
    dolma_disk._verify_files(folder, manifest)
    artifacts = evidence['final_artifacts']
    expected = {(rule, size) for rule in (*RULES, 'random_s17', 'random_s29', 'random_s43')
                for size in (16384, 32768)}
    observed, main = set(), []
    for artifact in artifacts:
        path = root / artifact['file']
        if path.stat().st_size != artifact['bytes'] or file_sha256(path) != artifact['sha256']:
            raise ValueError('Tokenizador alterado: ' + str(path))
        # El nombre completo distingue las semillas aleatorias; el modelo de
        # datos guarda rule=random para las tres, como en el constructor.
        name, size = path.stem.rsplit('_', 1)
        key = name, int(size)
        if key in observed:
            raise ValueError('Artefacto repetido')
        observed.add(key)
        tok = tokenizers.load_tokenizer(path)
        if (tok.pretokenization != 'gpt2' or len(tok.vocabulary) != int(size)
                or tok.rule != ('random' if name.startswith('random_s') else name)):
            raise ValueError('Regla, vocabulario o codificación incompatibles')
        if tok.vocabulary[:256] != tuple(bytes([b]) for b in range(256)):
            raise ValueError('Cobertura de bytes incompleta')
        if int(size) == 32768 and name in RULES:
            main.append({'rule': name, 'path': _relative(root, path),
                         'sha256': artifact['sha256'], 'pieces': len(tok.vocabulary)})
    if observed != expected:
        raise ValueError('Matriz de artefactos incompleta o inesperada')
    matrix = main_matrix()
    counts = scale.parameter_counts(scale.MODEL_LADDER['xl'], 32768)
    return {'status': 'inputs_verified_main_not_authorized',
            'manifest_sha256': spec['manifest_sha256'],
            'tokenizer_evidence_sha256': spec['tokenizer_evidence_sha256'],
            'internal_audit': 'reused_after_all_member_hashes_match',
            'external_reserves': 'pending_issue_31', 'artifacts_verified': len(observed),
            'main_tokenizers': sorted(main, key=lambda r: r['rule']), 'matrix': matrix,
            'parameters': counts, 'train_available': audit['splits']['train'],
            'tokenizer_exposure': evidence['samples'],
            'main_exposure_status': 'not_executed',
            'selected_order': evidence['selected_order'], 'selected_alpha': evidence['selected_alpha'],
            'seconds': time.perf_counter() - started}


def probe_encoding(root: Path, spec: dict, output: Path, verified: dict) -> dict:
    """Medir codificación CPU en prefijos comunes y comprobar igualdad de flujo.

    Se usan train/model_dev ya identificados. Las métricas no eligen parámetros
    ni estiman desempeño; no se copian textos al recibo ni se abre ninguna reserva.
    """
    validate_spec(spec)
    root, output = Path(root), Path(output)
    if verified.get('status') != 'inputs_verified_main_not_authorized':
        raise ValueError('Comprobar entradas antes de codificar')
    if (verified.get('manifest_sha256') != spec['manifest_sha256']
            or verified.get('tokenizer_evidence_sha256') != spec['tokenizer_evidence_sha256']):
        raise ValueError('El recibo de entradas pertenece a otro preflight')
    output.mkdir(parents=True, exist_ok=False)
    samples = {}
    data = {}
    for name, limit in (('train', spec['probe_train_max_bytes']),
                        ('model_dev', spec['probe_dev_max_bytes'])):
        docs, groups, _ = read_documents_prefix(root / spec['corpus_root'] / (name + '.jsonl'), 'en', limit)
        data[name] = docs
        samples[name] = document_exposure(docs, groups)
    rows = []
    for item in verified['main_tokenizers']:
        path = root / item['path']
        if file_sha256(path) != item['sha256']:
            raise ValueError('Tokenizador cambió después del preflight')
        tok = tokenizers.load_tokenizer(path)
        lengths = np.array([len(p) for p in tok.vocabulary] + [0], dtype=np.int64)
        for name, docs in data.items():
            started = time.perf_counter()
            meta = tokenizers.encode_to_file(tok, docs, output / f"{item['rule']}_{name}.bin",
                                             block_tokens=4096, cache_limit=65536)
            stream = tokenizers.open_stream(output / f"{item['rule']}_{name}.bin", meta)
            reference = tokenizers.encode_documents(tok, docs)
            if not np.array_equal(stream, reference):
                raise AssertionError('Flujo por bloques distinto de la referencia')
            if int(lengths[stream].sum()) != samples[name]['text_bytes']:
                raise AssertionError('La codificación no conservó bytes')
            bos = len(tok.vocabulary)
            if int(np.sum(stream == bos)) != len(docs):
                raise AssertionError('Fronteras documentales incompatibles')
            rows.append({'rule': item['rule'], 'split': name, 'stream_tokens_including_bos': len(stream),
                         'documents': len(docs), 'text_bytes': samples[name]['text_bytes'],
                         'dtype': meta['dtype'], 'stream_bytes': (output / f"{item['rule']}_{name}.bin").stat().st_size,
                         'stream_sha256': meta['sha256'], 'seconds': time.perf_counter() - started,
                         'scope': 'CPU prefix engineering check; not a full-corpus rate'})
    return {'samples': samples, 'rows': rows, 'test_opened': False}


def planning_scenario(root: Path, spec: dict, verified: dict) -> dict:
    """Actualizar solo el escenario aritmético con compresión medida en desarrollo.

    Reutiliza la velocidad histórica de 100 pasos, no una calibración nueva.
    Incluye BOS por documento y padding final aproximados; la tasa, mezcla y
    tiempos de evaluación/codificación/checkpoints requieren medición propia.
    """
    validate_spec(spec)
    evidence = json.loads((Path(root) / spec['tokenizer_evidence']).read_text())
    measured = {r['rule']: r['bytes_per_token'] for r in evidence['T1_final_signal_dev']
                if r['vocabulary_size'] == 32768 and r['rule'] in RULES}
    rate = spec.get('historical_positions_per_second')
    context = scale.MODEL_LADDER['xl']['context']
    data = verified['train_available']
    rows = []
    for cell in main_matrix():
        approx_tokens = data['bytes'] / measured[cell['rule']] + data['documents']
        positions = math.ceil((approx_tokens - 1) / context) * context * spec['epochs_proposed']
        rows.append({**cell, 'bytes_per_token_source': 'signal_dev used in tokenizer selection',
                     'bytes_per_token': measured[cell['rule']], 'estimated_positions': positions,
                     'estimated_flops': positions * scale.flops_per_token(scale.MODEL_LADDER['xl'], 32768),
                     'historical_rate_gpu_hours': None if rate is None else positions / rate / 3600})
    return {'status': 'planning_only_not_approved', 'epochs_proposed': spec['epochs_proposed'],
            'historical_positions_per_second': rate, 'historical_rate_source': spec['historical_rate_source'],
            'rows': rows, 'gpu_hours_total': None if rate is None else sum(r['historical_rate_gpu_hours'] for r in rows),
            'limits': ['No mide velocidad sostenida ni aprueba presupuesto/slots.',
                       'Compresión de desarrollo; no se codificó todo train para esta cuenta.',
                       'No incluye por separado codificación, evaluación final, checkpoints, fallos ni mantenimiento.']}


def prepare_calibration_bundle(root: Path, spec: dict, output: Path, verified: dict) -> dict:
    """Materializar solo prefijos identificados y dos tokenizadores para #13.

    El llamador verifica primero todas las entradas con `check_inputs`. Este
    bundle permite llevar la calibración al laboratorio sin transferir el
    corpus completo. No es un nuevo split ni configura la corrida principal.
    """
    import shutil
    validate_spec(spec)
    if (verified.get('status') != 'inputs_verified_main_not_authorized'
            or verified.get('manifest_sha256') != spec['manifest_sha256']
            or verified.get('tokenizer_evidence_sha256') != spec['tokenizer_evidence_sha256']):
        raise ValueError('Verificar las mismas entradas antes de preparar el bundle')
    root, output = Path(root), Path(output)
    plan = spec['gpu_calibration_plan']
    if plan['rules'] != ['bpe', 'information']:
        raise ValueError('La calibración acotada comprende BPE e información')
    limits = {'train': plan['train_prefix_max_bytes'], 'model_dev': plan['model_dev_prefix_max_bytes']}
    if any(type(v) is not int or v < 1 for v in limits.values()):
        raise ValueError('Prefijos positivos en bytes')
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / spec['corpus_manifest']).read_text())
    bundle = dict(status='bounded_calibration_only', main_launch_enabled=False,
                  manifest_sha256=spec['manifest_sha256'],
                  tokenizer_evidence_sha256=spec['tokenizer_evidence_sha256'],
                  samples={}, files=[], source_split_sha256={})
    for split, limit in limits.items():
        docs, groups, _ = read_documents_prefix(root / spec['corpus_root'] / (split + '.jsonl'), 'en', limit)
        bundle['samples'][split] = document_exposure(docs, groups)
        bundle['source_split_sha256'][split] = manifest['splits'][split]['sha256']
        with (output / (split + '.jsonl')).open('w', encoding='utf-8') as handle:
            for text, group in zip(docs, groups):
                handle.write(json.dumps({'texts': {'en': text}, 'group': group}, ensure_ascii=False) + '\n')
    for item in verified['main_tokenizers']:
        if item['rule'] not in plan['rules']:
            continue
        source = root / item['path']
        if file_sha256(source) != item['sha256']:
            raise ValueError('Tokenizador cambió después de verificar entradas')
        target = output / (item['rule'] + '_32768.json')
        shutil.copyfile(source, target)
        if file_sha256(target) != item['sha256']:
            raise ValueError('Copia incompatible')
    for path in sorted(output.iterdir()):
        bundle['files'].append(dict(path=path.name, bytes=path.stat().st_size, sha256=file_sha256(path)))
    (output / 'calibration_bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + '\n')
    return bundle
