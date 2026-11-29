"""Selección intrínseca finita de #30, sin modelos neuronales ni test.

Cada candidato se ejecuta en un proceso nuevo: los modelos de n-gramas no
quedan acumulados en RAM. El presupuesto de pared es conjunto para la
selección y el máximo residente se vigila en Linux. Un corte invalida toda
la selección; no se elige entre los candidatos que sobrevivieron.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


@contextmanager
def _sigterm_as_exception():
    """Permitir limpieza y recibo incompleto ante SIGTERM en el hilo principal.

    SIGTERM conserva su intención de detener el proceso (salida 143), pero
    atraviesa los bloques finally antes de salir. Se restaura el manejador
    del llamador; las llamadas anidadas del runner y el monitor son seguras.
    Los hilos secundarios no pueden instalar manejadores de señales.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def write_json(path, value):
    """Reemplazo atómico de un recibo, sin valores NaN ni texto del corpus."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def validate_protocol(config):
    """Rechazar grillas ambiguas y cambios de partición antes de ejecutar."""
    p = config['selection_protocol']
    for key in ('candidate_orders', 'candidate_alphas'):
        if not p[key] or len(set(p[key])) != len(p[key]):
            raise ValueError('Candidatos vacíos o repetidos: ' + key)
    if any(type(n) is not int or n < 1 for n in p['candidate_orders']):
        raise ValueError('Órdenes enteros positivos')
    if any(isinstance(a, bool) or not math.isfinite(a) or not 0 < a <= 1 for a in p['candidate_alphas']):
        raise ValueError('Alpha finito en (0,1]')
    for n in (p['selection_train_max_bytes'], p['selection_dev_max_bytes'], p['selection_vocabulary_size']):
        if type(n) is not int or n < 1:
            raise ValueError('Tamaños enteros positivos')
    if p['selection_vocabulary_size'] < max(config['sizes']) or min(config['sizes']) < 256:
        raise ValueError('La selección debe alcanzar todos los tamaños finales')
    if config['pretokenization'] != 'gpt2' or config['language'] != 'en':
        raise ValueError('Este protocolo principal conserva gpt2 e inglés')
    if set(config['rules']) != {'bpe', 'bpe_a', 'information', 'dispersion', 'random'} or len(config['rules']) != 5:
        raise ValueError('Conservar las cinco reglas del piloto principal')
    if not config['random_seeds'] or len(set(config['random_seeds'])) != len(config['random_seeds']):
        raise ValueError('Semillas aleatorias vacías o repetidas')
    if Path(config['train']).name != 'train.jsonl' or Path(config['dev']).name != 'signal_dev.jsonl':
        raise ValueError('Seleccionar únicamente con train/signal_dev')
    ratio = p['compression_screen_ratio']
    if isinstance(ratio, bool) or not math.isfinite(ratio) or ratio < 1:
        raise ValueError('Filtro de compresión finito >=1')
    budget = p['resource_plan']
    for key in ('wall_limit_seconds', 'peak_rss_limit_bytes'):
        if isinstance(budget[key], bool) or not math.isfinite(budget[key]) or budget[key] <= 0:
            raise ValueError('Presupuesto finito positivo')
    return p


def choose_order(rows, expected):
    """NLL en bits/byte; empate exacto al menor orden; grilla completa."""
    if len(rows) != len(expected) or {r['order'] for r in rows} != set(expected):
        raise ValueError('No elegir con órdenes faltantes o repetidos')
    for row in rows:
        if not math.isfinite(row['nll_bits_per_byte']) or row['nll_bits_per_byte'] < 0:
            raise ValueError('NLL no válida')
    return min(rows, key=lambda r: (r['nll_bits_per_byte'], r['order']))['order']


def choose_alpha(rows, expected, ratio_limit):
    """Menor CV elegible; empate exacto a mayor alpha, sin ampliar grilla.

    El criterio puede favorecer alpha pequeño al permitir más fusiones. Mide
    la intervención intrínseca buscada; no demuestra mejora de BPB ni H1
    independiente, que se evalúa después fuera de signal_dev.
    """
    if len(rows) != len(expected) or {r['alpha'] for r in rows} != set(expected):
        raise ValueError('No elegir con alpha faltantes o repetidos')
    for r in rows:
        for key in ('cv', 'token_ratio'):
            if not math.isfinite(r[key]) or r[key] < 0:
                raise ValueError('Métrica no válida')
    eligible = [r for r in rows if r['complete'] and r['reversible'] and r['token_ratio'] <= ratio_limit]
    if not eligible:
        raise ValueError('Ningún alpha elegible; no ampliar grilla')
    return min(eligible, key=lambda r: (r['cv'], -r['alpha']))['alpha']


@_sigterm_as_exception()
def run_bounded(command, *, cwd, log_path, deadline, rss_limit_bytes):
    """Vigilar un worker propio en Linux y terminar su grupo al cortar.

    El sondeo cada 50 ms no es un límite duro del kernel: puede haber un
    exceso breve. Se informa VmHWM y se rechaza también al finalizar si el
    máximo observado excede la cota. No se usan RLIMIT_AS como si fueran RSS.
    """
    if not sys.platform.startswith('linux'):
        raise ValueError('Monitor RSS implementado solo para Linux')
    if not math.isfinite(deadline) or not math.isfinite(rss_limit_bytes) or rss_limit_bytes <= 0:
        raise ValueError('Límites inválidos')
    if time.monotonic() >= deadline:
        return {'status': 'time_limit', 'returncode': None, 'peak_rss_bytes': 0, 'wall_seconds': 0}
    started, peak, reason = time.monotonic(), 0, None
    with Path(log_path).open('x', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    for line in Path(f'/proc/{process.pid}/status').read_text().splitlines():
                        if line.startswith(('VmRSS:', 'VmHWM:')):
                            peak = max(peak, int(line.split()[1]) * 1024)
                except FileNotFoundError:
                    pass
                if peak > rss_limit_bytes:
                    reason = 'memory_limit'
                elif time.monotonic() >= deadline:
                    reason = 'time_limit'
                if reason or process.poll() is not None:
                    break
                time.sleep(0.05)
        finally:
            # También limpiar al interrumpir el padre; nunca dejar un worker
            # construyendo mientras el notebook ya informa un corte.
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    return {'status': reason or ('completed' if process.returncode == 0 else 'failed'), 'pid': process.pid,
            'returncode': process.returncode, 'peak_rss_bytes': peak,
            'wall_seconds': time.monotonic() - started, 'memory_source': 'proc_VmHWM_poll_50ms'}


@_sigterm_as_exception()
def run_selection(root, config, output, *, snapshot_root, fixture=False, final=False, final_seconds=None):
    """Ejecutar selección o construcción; guardar progreso aun ante fallos.

    `fixture=True` permite comprobar el circuito con un manifiesto pequeño;
    sus recibos no sirven como selección científica para construir finales.
    En el principal se exige manifiesto idéntico y auditoría local completa.
    Nunca abre reservas. La auditoría lee model_dev solo para integridad.
    """
    from . import dolma_disk
    from .scale_run import file_sha256

    root, output, snapshot_root = Path(root), Path(output), Path(snapshot_root)
    verification_started = time.monotonic()
    p = validate_protocol(config)
    if final and (final_seconds is None or not math.isfinite(final_seconds) or final_seconds <= 0):
        raise ValueError('La construcción final requiere presupuesto de pared explícito')
    manifest_path = snapshot_root / 'manifest.json'
    canonical = root / config['corpus_manifest']
    if not manifest_path.is_file():
        raise FileNotFoundError('Falta snapshot local: ' + str(manifest_path))
    if file_sha256(manifest_path) != file_sha256(canonical):
        raise ValueError('El manifiesto local difiere del publicado')
    manifest = json.loads(manifest_path.read_text())
    train, dev = snapshot_root / 'train.jsonl', snapshot_root / 'signal_dev.jsonl'
    for name, path in (('train', train), ('signal_dev', dev)):
        if file_sha256(path) != manifest['splits'][name]['sha256']:
            raise ValueError('Hash de entrada incompatible: ' + name)
    # Auditoría científica del snapshot completo antes de medir. El modo
    # fixture se marca siempre, incluso si usa nombres iguales a los reales.
    print('Verificando auditoría interna del snapshot' if not fixture else 'Comprobando fixture', flush=True)
    audit_started = time.monotonic()
    audit = {'status': 'fixture_only'} if fixture else dolma_disk.audit(snapshot_root)
    audit_seconds = time.monotonic() - audit_started
    identity = {'manifest_sha256': file_sha256(manifest_path),
                'train_sha256': file_sha256(train), 'signal_dev_sha256': file_sha256(dev)}
    selection_path = output / 'selection.json'
    if final:
        previous = json.loads(selection_path.read_text())
        if previous['status'] != 'selected' or previous['fixture'] != fixture or previous['identity'] != identity or previous['config'] != config:
            raise ValueError('No hay selección compatible y completa')
        if not fixture and previous['fixture']:
            raise ValueError('Un fixture no fija parámetros principales')
        receipt_path = output / 'final_build.json'
    else:
        receipt_path = selection_path
        output.mkdir(parents=True, exist_ok=False)
    if receipt_path.exists():
        raise FileExistsError('No sobrescribir un recibo de ejecución')
    receipt = {'format': 'tokenizer_selection_v1', 'status': 'running', 'fixture': fixture,
               'identity': identity, 'config': config, 'audit': audit, 'jobs': [],
               'audit_seconds': audit_seconds, 'input_verification_seconds': time.monotonic() - verification_started,
               'selected_order': None, 'selected_alpha': None,
               'scope': 'train/signal_dev; H1 independiente pendiente en model_dev/test; Transformer no ejecutado'}
    write_json(receipt_path, receipt)
    selection_started = time.monotonic()
    deadline = selection_started + (final_seconds if final else p['resource_plan']['wall_limit_seconds'])
    sample_identity, code_identity = None, None

    def job(name, order, alpha, rules, *, signal_only=False, sizes=None):
        nonlocal sample_identity, code_identity
        folder = output / name
        command = [sys.executable, str(root / 'scripts/build_pilot_tokenizers.py'),
                   '--train', str(train), '--dev', str(dev), '--language', config['language'],
                   '--pretokenization', config['pretokenization'], '--train-max-bytes', str(p['selection_train_max_bytes']),
                   '--dev-max-bytes', str(p['selection_dev_max_bytes']), '--order', str(order), '--alpha', str(alpha),
                   '--signal-seed', str(config['signal_seed']), '--corpus-manifest', str(manifest_path),
                   '--out-dir', str(folder), '--sizes', *map(str, sizes or [p['selection_vocabulary_size']]),
                   '--random-seeds', *map(str, config['random_seeds']), '--rules', *rules]
        if signal_only:
            command.append('--signal-only')
        print('Ejecutando ' + name, flush=True)
        result = run_bounded(command, cwd=root, log_path=output / (name + '.log'), deadline=deadline,
                             rss_limit_bytes=p['resource_plan']['peak_rss_limit_bytes'])
        receipt['jobs'].append({'name': name, 'command': command, **result})
        write_json(receipt_path, receipt)
        if result['status'] != 'completed':
            raise RuntimeError('Candidato incompleto: ' + name + ': ' + result['status'])
        summary = json.loads((folder / 'summary.json').read_text())
        if summary['process_peak_rss_bytes'] > p['resource_plan']['peak_rss_limit_bytes']:
            raise RuntimeError('Máximo RSS del worker excedió el presupuesto: ' + name)
        observed = [summary['provenance'][s] for s in ('train_selection', 'dev_selection')]
        if sample_identity is not None and observed != sample_identity:
            raise ValueError('Los candidatos no vieron las mismas muestras')
        sample_identity = observed
        code = summary['provenance']['code_sha256']
        if code_identity is not None and code_identity != code:
            raise ValueError('El código cambió durante la ejecución')
        code_identity = code
        return summary

    try:
        if final:
            order, alpha = previous['selected_order'], previous['selected_alpha']
            summary = job('final', order, alpha, config['rules'], sizes=config['sizes'])
            expected = {(rule if rule != 'random' else f'random_s{seed}', size)
                        for rule in config['rules'] for seed in (config['random_seeds'] if rule == 'random' else [17])
                        for size in config['sizes']}
            if summary['skipped'] or {(r['rule'], r['vocabulary_size']) for r in summary['rows']} != expected:
                raise ValueError('Matriz final incompleta')
            if sample_identity != previous['sample_identity']:
                raise ValueError('Muestra final distinta de la selección')
            if code_identity != previous['code_identity']:
                raise ValueError('Código final distinto de la selección')
            receipt.update(status='built', selected_order=order, selected_alpha=alpha, rows=summary['rows'])
        else:
            orders = []
            for order in p['candidate_orders']:
                s = job(f'order_{order}', order, 1.0, ['bpe'], signal_only=True)
                orders.append({'order': order, 'nll_bits_per_byte': s['signal_dev_nll_bits_per_byte']})
            order = choose_order(orders, p['candidate_orders'])
            receipt['orders'] = orders
            alphas = []
            signal_nll = next(r['nll_bits_per_byte'] for r in orders if r['order'] == order)
            bpe_reference = None
            for index, alpha in enumerate(p['candidate_alphas']):
                s = job(f'alpha_{index}', order, alpha, ['bpe', 'information'])
                nll = s['signal_dev_nll_bits_per_byte']
                if signal_nll is not None and nll != signal_nll:
                    raise ValueError('Señal evaluadora distinta entre alpha')
                signal_nll = nll
                by_rule = {r['rule']: r for r in s['rows']}
                if 'bpe' in by_rule:
                    saved_bpe = json.loads(Path(by_rule['bpe']['file']).read_text())
                    # Alpha se registra en metadatos pero no debe cambiar
                    # las piezas ni las fusiones del BPE de referencia.
                    current_bpe = [saved_bpe['pieces_hex'], saved_bpe['merges'], by_rule['bpe']['tokens']]
                    if bpe_reference is not None and current_bpe != bpe_reference:
                        raise ValueError('BPE de referencia cambió entre candidatos')
                    bpe_reference = current_bpe
                # Un vocabulario incompleto se informa como no elegible. Si
                # el worker falló, en cambio, se invalida toda la búsqueda.
                complete = all(r in by_rule for r in ('bpe', 'information'))
                info = by_rule.get('information', {})
                alphas.append({'alpha': alpha, 'complete': complete,
                               'reversible': complete and info['reversible_documents'] == s['dev_documents'],
                               'cv': info.get('information_cv', 0.0),
                               'token_ratio': info['tokens'] / by_rule['bpe']['tokens'] if complete else 0.0})
                receipt['alphas'] = alphas
                write_json(receipt_path, receipt)
            alpha = choose_alpha(alphas, p['candidate_alphas'], p['compression_screen_ratio'])
            receipt.update(status='selected', selected_order=order, selected_alpha=alpha)
        receipt['sample_identity'] = sample_identity
        receipt['code_identity'] = code_identity
    except BaseException as error:
        receipt.update(status='incomplete', selected_order=None, selected_alpha=None, error=f'{type(error).__name__}: {error}')
        receipt['wall_seconds_after_audit'] = time.monotonic() - selection_started
        write_json(receipt_path, receipt)
        raise
    receipt['wall_seconds_after_audit'] = time.monotonic() - selection_started
    write_json(receipt_path, receipt)
    return receipt
