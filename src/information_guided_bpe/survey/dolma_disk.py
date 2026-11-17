"""Preparar prefijos locales de Dolma con agrupación y selección en SQLite.

Conserva el orden y las reglas del piloto, pero documentos, padres, shingles,
bandas y selección viven en disco. No descarga fuentes ni certifica test.
El manifiesto v1 usa archivos de grupos, en vez de listas crecientes en RAM.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
import sqlite3
import tempfile
import unicodedata
from urllib.parse import urlsplit
import zlib

import numpy as np

from . import dolma_pilot

FORMAT = "dolma_disk_manifest_v1"
SPLITS = ("train", "signal_dev", "model_dev")


class PreparationInterrupted(RuntimeError):
    """Interrupción cooperativa después de un checkpoint confirmado en disco."""


def sha(path: Path, block: int = 1 << 20) -> str:
    """Hash por bloques, también para corpus que no entra en memoria."""
    if block < 1:
        raise ValueError('Bloque de hash positivo')
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    partial = path.with_name(path.name + '.part')
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    partial.replace(path)


def iter_prefix_lines(path, limit, report, *, block=1 << 16, max_record_bytes=16 << 20):
    """Descomprimir un miembro gzip por bloques y descartar solo su cola sin LF.

    Un prefijo gzip puede terminar antes del footer deliberadamente. Se
    distingue esa situación de corrupción detectada por zlib. La salida total
    y la longitud de una línea están acotadas; superar un límite falla, no
    filtra documentos silenciosamente. No se admiten miembros concatenados.
    """
    if min(limit, block, max_record_bytes) < 1:
        raise ValueError('Límites de lectura positivos')
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    total, pending = 0, b''
    with Path(path).open('rb') as handle:
        while compressed := handle.read(block):
            if decoder.eof:
                raise ValueError('Hay datos después del primer miembro gzip')
            # zlib puede consumir toda la entrada y retener salida cuando una
            # llamada llena max_length: unconsumed_tail queda vacío. Se sigue
            # llamando mientras la salida llene el tamaño pedido; si no, la
            # última línea completa de un prefijo se perdería como cola sin LF.
            pending_output = True
            while compressed or pending_output:
                size = min(block, limit - total + 1)
                output = decoder.decompress(compressed, size)
                compressed = decoder.unconsumed_tail
                pending_output = len(output) == size
                total += len(output)
                if total > limit:
                    raise ValueError('El prefijo excede el límite de descompresión')
                if decoder.unused_data:
                    raise ValueError('Hay datos después del primer miembro gzip')
                parts = (pending + output).split(b'\n')
                pending = parts.pop()
                for line in parts:
                    if len(line) > max_record_bytes:
                        raise ValueError('Registro JSONL supera max_record_bytes')
                    yield line
                if len(pending) > max_record_bytes:
                    raise ValueError('Registro JSONL supera max_record_bytes')
    report.update(decompressed_bytes=total, discarded_tail_bytes=len(pending), gzip_eof=decoder.eof)


def select_shards(url_list: str, quotas: dict, seed: int) -> list[dict]:
    """Elegir shards de la lista oficial por hash, sin mirar su contenido.

    `quotas` asigna a cada directorio de fuente la cantidad de shards. El
    orden es el hash de (semilla, URL): no depende del orden de la lista ni
    privilegia los primeros shards. El nombre local deriva del archivo.
    """
    urls = [line.strip() for line in url_list.splitlines() if line.strip()]
    if len(urls) != len(set(urls)):
        raise ValueError('La lista de URLs tiene repetidos')
    result = []
    for directory, count in quotas.items():
        pool = sorted((u for u in urls if u.split('/')[-2] == directory),
                      key=lambda u: dolma_pilot.signature([seed, u]))
        if not 1 <= count <= len(pool):
            raise ValueError(f'Cuota inválida para {directory}: {count} de {len(pool)} shards')
        for url in pool[:count]:
            stem = url.rsplit('/', 1)[-1]
            if not stem.endswith('.json.gz'):
                raise ValueError('Shard con formato inesperado: ' + url)
            result.append({'name': stem[:-len('.json.gz')].replace('-', '_'), 'url': url})
    return sorted(result, key=lambda s: s['name'])


def _excluded(host, suffixes):
    return any(host == suffix or host.endswith('.' + suffix) for suffix in suffixes)


RECORD_FORMATS = ("dolma", "c4")


def _validate(config):
    if config.get('record_format', 'dolma') not in RECORD_FORMATS:
        raise ValueError('Formato de registro desconocido: ' + repr(config.get('record_format')))
    for suffix in config.get('excluded_host_suffixes', ()):
        if not suffix or suffix != suffix.lower() or suffix.startswith('.') or '/' in suffix:
            raise ValueError('Sufijo de host excluido inválido: ' + repr(suffix))
    if (set(config['split_bytes']) != set(SPLITS) or set(config['split_percentages']) != set(SPLITS)
            or sum(config['split_percentages'].values()) != 100
            or any(config['split_bytes'][s] < 1 or config['split_percentages'][s] < 0 for s in SPLITS)):
        raise ValueError('Declarar train/signal_dev/model_dev y porcentajes que sumen 100')
    if (not 0 <= config['near_jaccard'] <= 1 or config['minhash_permutations'] < 1
            or config['minhash_bands'] < 1
            or config['minhash_permutations'] % config['minhash_bands'] or config['max_shingles'] < 1
            or not 1 <= config['min_document_bytes'] <= config['max_document_bytes']):
        raise ValueError('Parámetros de documentos/MinHash inválidos')
    names = [s['name'] for s in config['sources']]
    if not names or len(names) != len(set(names)) or any(Path(n).name != n or n in ('', '.', '..') for n in names):
        raise ValueError('Nombres de fuentes vacíos, repetidos o no locales')
    for source in config['sources']:
        for reserved in config['reserved_sources']:
            if ('/' + reserved + '/' in source['url'] or source['name'] == reserved
                    or source['name'].startswith(reserved + '_')):
                raise ValueError('Una fuente reservada no se prepara como train')


def _receipts(raw_root, config):
    result = []
    for source in config['sources']:
        path = raw_root / (source['name'] + '.gz.prefix')
        entry = json.loads(path.with_suffix('.receipt.json').read_text(encoding='utf-8'))
        if (entry['name'] != source['name'] or entry['url'] != source['url']
                or entry['bytes'] != config['prefix_bytes'] or path.stat().st_size != entry['bytes']
                or entry['url_list_sha256'] != config['url_list_sha256'] or sha(path) != entry['sha256']):
            raise ValueError('Prefijo/recibo incompatible: ' + source['name'])
        result.append(entry)
    return result


def _get(db, key, default=None):
    row = db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else default


def _put(db, key, value):
    db.execute('INSERT OR REPLACE INTO meta VALUES (?, ?)', (key, json.dumps(value, sort_keys=True)))


def _open(path, identity, cache_mib):
    db = sqlite3.connect(path)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if tables and ('meta' not in tables or _get(db, 'identity') != identity):
        db.close()
        raise ValueError('Workspace incompatible: usar otro directorio de corpus')
    db.execute(f'PRAGMA cache_size={-1024 * cache_mib}')
    db.execute('PRAGMA temp_store=FILE')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sources(name TEXT PRIMARY KEY, complete INTEGER, counts TEXT, parse TEXT);
        CREATE TABLE IF NOT EXISTS records(seq INTEGER PRIMARY KEY, id TEXT, source_id TEXT,
            source TEXT, host TEXT, text TEXT, size INTEGER, sort_key TEXT);
        CREATE INDEX IF NOT EXISTS record_order ON records(id, seq);
        CREATE INDEX IF NOT EXISTS record_source ON records(source);
        CREATE TABLE IF NOT EXISTS parents(host TEXT PRIMARY KEY, parent TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS exact(digest TEXT PRIMARY KEY, host TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS retained(kept_id INTEGER PRIMARY KEY, seq INTEGER UNIQUE,
            host TEXT, sample BLOB, sort_key TEXT, size INTEGER, group_name TEXT, split TEXT);
        CREATE INDEX IF NOT EXISTS selected_order ON retained(split, sort_key, kept_id);
        CREATE TABLE IF NOT EXISTS buckets(band INTEGER, signature BLOB, kept_id INTEGER,
            PRIMARY KEY(band, signature, kept_id)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS counts(name TEXT PRIMARY KEY, value INTEGER);
        CREATE TABLE IF NOT EXISTS selected(split TEXT, kept_id INTEGER PRIMARY KEY, group_name TEXT);
        CREATE INDEX IF NOT EXISTS selected_groups ON selected(split, group_name);
        CREATE TEMP TABLE current_keys(band INTEGER, signature BLOB);
    ''')
    if _get(db, 'identity') is None:
        _put(db, 'identity', identity)
        _put(db, 'stage', 'ingest')
        db.commit()
    return db


def _stop(should_stop, stage, count):
    if should_stop is not None and should_stop(stage, count):
        raise PreparationInterrupted(f'Checkpoint de preparación: {stage}, {count}')


def _ingest(db, raw_root, config, batch_size, max_record_bytes, should_stop):
    for source in config['sources']:
        existing = db.execute('SELECT complete FROM sources WHERE name=?', (source['name'],)).fetchone()
        if existing and existing[0]:
            continue
        # Un gzip no ofrece un offset descomprimido reanudable sin su estado.
        # Se repite solo la fuente incompleta; las anteriores se conservan.
        db.execute('DELETE FROM records WHERE source=?', (source['name'],))
        db.execute('INSERT OR REPLACE INTO sources VALUES (?,0,?,?)', (source['name'], '{}', '{}'))
        db.commit()
        counts, parse = Counter(), {}
        # Clave optativa: sin ella el comportamiento es el del piloto.
        excluded = tuple(config.get('excluded_host_suffixes', ()))
        # Dolma guarda la URL en metadata y trae id; C4 trae la URL arriba y no trae id.
        c4 = config.get('record_format', 'dolma') == 'c4'
        lines = iter_prefix_lines(raw_root / (source['name'] + '.gz.prefix'),
                                  config['max_decompressed_bytes_per_source'], parse,
                                  max_record_bytes=max_record_bytes)
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            counts['documents_scanned'] += 1
            text = row['text']
            size = len(text.encode('utf-8'))
            if not config['min_document_bytes'] <= size <= config['max_document_bytes']:
                counts['documents_outside_size_bounds'] += 1
            else:
                try:
                    address = row.get('url', '') if c4 else row.get('metadata', {}).get('url', '')
                    host = (urlsplit(address).hostname or '').lower().removeprefix('www.')
                except ValueError:
                    host = None
                    counts['documents_with_invalid_url'] += 1
                if host == '':
                    counts['documents_without_host'] += 1
                elif host is not None and _excluded(host, excluded):
                    counts['documents_from_excluded_hosts'] += 1
                elif host is not None:
                    digest = hashlib.sha256(text.encode()).hexdigest()
                    db.execute('INSERT INTO records(id,source_id,source,host,text,size,sort_key) VALUES (?,?,?,?,?,?,?)',
                               (digest, f"{source['name']}:{number}" if c4 else str(row['id']), source['name'], host, text, size,
                                dolma_pilot.signature([config['seed'], digest])))
            if number % batch_size == 0:
                db.commit()
                _stop(should_stop, 'ingest', number)
        db.execute('UPDATE sources SET complete=1,counts=?,parse=? WHERE name=?',
                   (json.dumps(counts), json.dumps(parse), source['name']))
        db.commit()
        _stop(should_stop, 'source', counts['documents_scanned'])
    db.execute('INSERT OR IGNORE INTO parents SELECT host,host FROM records')
    _put(db, 'stage', 'cluster')
    db.commit()


def _find(db, host):
    root = host
    while True:
        parent = db.execute('SELECT parent FROM parents WHERE host=?', (root,)).fetchone()[0]
        if parent == root:
            break
        root = parent
    # Compresión en dos recorridos: no se almacena toda la cadena en Python.
    while host != root:
        parent = db.execute('SELECT parent FROM parents WHERE host=?', (host,)).fetchone()[0]
        db.execute('UPDATE parents SET parent=? WHERE host=?', (root, host))
        host = parent
    return root


def _union(db, a, b):
    a, b = sorted((_find(db, a), _find(db, b)))
    db.execute('UPDATE parents SET parent=? WHERE host=?', (a, b))


def _count(db, name):
    db.execute('INSERT INTO counts VALUES (?,1) ON CONFLICT(name) DO UPDATE SET value=value+1', (name,))


def _cluster(db, config, batch_size, should_stop):
    rng = np.random.default_rng(config['seed'])
    coefficients = rng.integers(1, 2**32, size=(config['minhash_permutations'], 2), dtype=np.uint64)
    width = config['minhash_permutations'] // config['minhash_bands']
    last_id, last_seq = _get(db, 'cluster_position', ['', 0])
    processed = _get(db, 'cluster_processed', 0)
    while True:
        rows = db.execute('SELECT seq,id,host,text,size,sort_key FROM records WHERE (id,seq)>(?,?) '
                          'ORDER BY id,seq LIMIT ?', (last_id, last_seq, batch_size)).fetchall()
        if not rows:
            break
        for seq, digest, host, text, size, sort_key in rows:
            words = re.findall(r'\w+', text.casefold())
            exact = hashlib.sha256(' '.join(words).encode()).hexdigest()
            duplicate = db.execute('SELECT host FROM exact WHERE digest=?', (exact,)).fetchone()
            if duplicate:
                _union(db, host, duplicate[0])
                _count(db, 'exact_duplicates')
            else:
                db.execute('INSERT INTO exact VALUES (?,?)', (exact, host))
                shingles = {int.from_bytes(hashlib.blake2b(' '.join(words[i:i+5]).encode(), digest_size=8).digest(), 'big')
                            for i in range(max(0, len(words) - 4))}
                sample = set(sorted(shingles)[:config['max_shingles']])
                if not sample:
                    _count(db, 'too_few_words')
                else:
                    values = np.array(sorted(sample), dtype=np.uint64)
                    with np.errstate(over='ignore'):
                        mins = np.min(coefficients[:, 0, None] * values[None, :] + coefficients[:, 1, None], axis=1)
                    keys = [(i, np.asarray(mins[i*width:(i+1)*width], dtype='>u8').tobytes())
                            for i in range(config['minhash_bands'])]
                    db.execute('DELETE FROM current_keys')
                    db.executemany('INSERT INTO current_keys VALUES (?,?)', keys)
                    candidates = db.execute('SELECT DISTINCT b.kept_id FROM buckets b JOIN current_keys k '
                                            'ON b.band=k.band AND b.signature=k.signature ORDER BY b.kept_id')
                    near = False
                    for (kept_id,) in candidates:
                        other_host, raw = db.execute('SELECT host,sample FROM retained WHERE kept_id=?', (kept_id,)).fetchone()
                        other = set(np.frombuffer(raw, dtype='>u8').tolist())
                        if len(sample & other) / len(sample | other) >= config['near_jaccard']:
                            _union(db, host, other_host)
                            near = True
                    if near:
                        _count(db, 'near_duplicates')
                    else:
                        raw = np.array(sorted(sample), dtype='>u8').tobytes()
                        kept_id = db.execute('INSERT INTO retained(seq,host,sample,sort_key,size) VALUES (?,?,?,?,?)',
                                             (seq, host, raw, sort_key, size)).lastrowid
                        db.executemany('INSERT INTO buckets VALUES (?,?,?)', [(band, key, kept_id) for band, key in keys])
            last_id, last_seq = digest, seq
            processed += 1
        _put(db, 'cluster_position', [last_id, last_seq])
        _put(db, 'cluster_processed', processed)
        db.commit()
        _stop(should_stop, 'cluster', processed)
    _put(db, 'stage', 'label')
    db.commit()


def _label(db, config, batch_size, should_stop):
    last = _get(db, 'label_position', 0)
    while True:
        rows = db.execute('SELECT kept_id,host FROM retained WHERE kept_id>? ORDER BY kept_id LIMIT ?',
                          (last, batch_size)).fetchall()
        if not rows:
            break
        for kept_id, host in rows:
            group = _find(db, host)
            bucket = int(dolma_pilot.signature([config['seed'], group])[:8], 16) % 100
            train = config['split_percentages']['train']
            signal = train + config['split_percentages']['signal_dev']
            split = 'train' if bucket < train else ('signal_dev' if bucket < signal else 'model_dev')
            db.execute('UPDATE retained SET group_name=?,split=? WHERE kept_id=?', (group, split, kept_id))
            last = kept_id
        _put(db, 'label_position', last)
        db.commit()
        _stop(should_stop, 'label', last)
    _put(db, 'stage', 'select')
    db.commit()


def _select(db, folder, config, batch_size, should_stop):
    db.execute('DELETE FROM selected')
    splits = {}
    for split in SPLITS:
        target = folder / (split + '.jsonl')
        partial = target.with_name(target.name + '.part')
        used, count, sources = 0, 0, Counter()
        digest = hashlib.sha256()
        with partial.open('wb') as handle:
            candidates = db.execute('SELECT kept_id,seq,size,group_name FROM retained '
                                    'WHERE split=? ORDER BY sort_key,kept_id', (split,))
            for scanned, (kept_id, seq, size, group) in enumerate(candidates, 1):
                if used + size <= config['split_bytes'][split]:
                    id_, source_id, source, host, text = db.execute(
                        'SELECT id,source_id,source,host,text FROM records WHERE seq=?', (seq,)).fetchone()
                    row = dict(id=id_, source_id=source_id, source=source, host=host, texts={'en': text}, group=group)
                    raw = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                    handle.write(raw)
                    digest.update(raw)
                    used += size
                    count += 1
                    sources[source] += 1
                    db.execute('INSERT INTO selected VALUES (?,?,?)', (split, kept_id, group))
                if scanned % batch_size == 0:
                    db.commit()
                    _stop(should_stop, 'select', scanned)
        if used < config['split_bytes'][split] * .95:
            db.rollback()
            raise ValueError(f'{split}: solo {used} bytes para {config["split_bytes"][split]}; ampliar insumos con otro protocolo')
        group_file = folder / (split + '.groups.jsonl')
        group_partial = group_file.with_name(group_file.name + '.part')
        group_hash, groups = hashlib.sha256(), 0
        with group_partial.open('wb') as handle:
            for (group,) in db.execute('SELECT DISTINCT group_name FROM selected WHERE split=? ORDER BY group_name', (split,)):
                raw = (json.dumps(group, ensure_ascii=False) + '\n').encode('utf-8')
                handle.write(raw)
                group_hash.update(raw)
                groups += 1
        splits[split] = {'path': target.name, 'sha256': digest.hexdigest(), 'bytes': {'en': used},
                         'fragments': count, 'group_count': groups, 'sources': dict(sources),
                         'groups_file': group_file.name, 'groups_sha256': group_hash.hexdigest()}
    overlap = db.execute('SELECT group_name FROM selected GROUP BY group_name HAVING COUNT(DISTINCT split)>1 LIMIT 1').fetchone()
    if overlap:
        raise AssertionError('Grupos compartidos entre splits')
    db.commit()
    # El manifiesto se publica únicamente después de todos los archivos.
    for split in SPLITS:
        for suffix in ('.jsonl', '.groups.jsonl'):
            target = folder / (split + suffix)
            target.with_name(target.name + '.part').replace(target)
    return splits


def prepare(root: Path, config: dict, *, raw_root: Path | None = None, batch_size=128,
            cache_mib=32, max_record_bytes=16 << 20, should_stop=None) -> dict:
    """Preparar SOLO insumos locales identificados por recibos y hashes.

    Los parámetros operativos no cambian selección ni grupos. La ingesta se
    reanuda por fuente (se repite la incompleta); clustering y etiquetado por
    transacciones de `batch_size` filas. La selección se reconstruye en disco.
    Un manifiesto final exige identidad y hashes antes de reutilizarse.
    """
    _validate(config)
    if min(batch_size, cache_mib, max_record_bytes) < 1:
        raise ValueError('Batch, caché y registro deben ser positivos')
    root = Path(root)
    folder = root / config['root']
    raw_root = Path(raw_root) if raw_root is not None else folder / 'raw'
    receipts = _receipts(raw_root, config)
    identity = {'format': FORMAT, 'config': config, 'sources': receipts,
                'code': {'dolma_disk.py': sha(Path(__file__)), 'dolma_pilot.py': sha(Path(dolma_pilot.__file__))},
                'environment': {'python': platform.python_version(), 'unicode': unicodedata.unidata_version,
                                'numpy': np.__version__, 'sqlite': sqlite3.sqlite_version}}
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (saved.get('identity') != identity or saved.get('format') != FORMAT
                or saved.get('config') != config or saved.get('downloads', {}).get('sources') != receipts):
            raise ValueError('Manifiesto incompatible: usar otro directorio de corpus')
        _verify_files(folder, saved)
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    database = folder / 'workspace.sqlite3'
    if not database.exists() and any((folder / (s + '.jsonl')).exists() for s in SPLITS):
        raise ValueError('Hay splits sin workspace propio: usar otro directorio de corpus')
    db = _open(database, identity, cache_mib)
    try:
        if _get(db, 'stage') == 'ingest':
            _ingest(db, raw_root, config, batch_size, max_record_bytes, should_stop)
        if _get(db, 'stage') == 'cluster':
            _cluster(db, config, batch_size, should_stop)
        if _get(db, 'stage') == 'label':
            _label(db, config, batch_size, should_stop)
        splits = _select(db, folder, config, batch_size, should_stop)
        diagnostics = Counter()
        ingestion = {}
        for name, counts, parse in db.execute('SELECT name,counts,parse FROM sources ORDER BY name'):
            diagnostics.update(json.loads(counts))
            ingestion[name] = json.loads(parse)
        diagnostics.update(dict(db.execute('SELECT name,value FROM counts')))
        diagnostics['retained_before_split'] = db.execute('SELECT COUNT(*) FROM retained').fetchone()[0]
        _put(db, 'stage', 'complete')
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()
    manifest = {'format': FORMAT, 'corpus': 'Dolma', 'config': config, 'identity': identity,
                'splits': splits, 'diagnostics': dict(diagnostics), 'ingestion': ingestion,
                'downloads': {'sources': receipts, 'compressed_bytes': sum(r['bytes'] for r in receipts)},
                'workspace_bytes': database.stat().st_size,
                'grouping': 'host completo y componentes de copias detectadas antes del split; MinHash aproximado',
                'reserved_sources': config['reserved_sources'],
                'test_status': 'no descargado ni abierto; fuentes candidatas requieren auditoría cruzada'}
    _json(manifest_path, manifest)
    return manifest


def _verify_files(folder, manifest):
    for split in manifest['splits'].values():
        for name, digest in ((split['path'], split['sha256']), (split['groups_file'], split['groups_sha256'])):
            if Path(name).name != name:
                raise ValueError('Ruta de artefacto no local al manifiesto')
            if sha(folder / name) != digest:
                raise ValueError('Artefacto preparado alterado: ' + name)


def audit(folder: Path, *, cache_mib=32) -> dict:
    """Auditar archivos finales sin usar el workspace de preparación.

    Verifica hashes, bytes, IDs, hosts, grupos y copias normalizadas exactas.
    No es una búsqueda exhaustiva de copias aproximadas ni audita reservas no
    abiertas. La base temporal evita conjuntos de IDs/grupos del tamaño del corpus.
    """
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format') != FORMAT:
        raise ValueError('Formato de manifiesto no reconocido')
    _validate(manifest['config'])
    if (manifest['identity']['config'] != manifest['config']
            or manifest['identity']['sources'] != manifest['downloads']['sources']):
        raise ValueError('Procedencia del manifiesto incompatible')
    if set(manifest['splits']) != set(SPLITS):
        raise ValueError('Splits de manifiesto incompatibles')
    _verify_files(folder, manifest)
    with tempfile.TemporaryDirectory(prefix='audit_', dir=folder) as temporary:
        db = sqlite3.connect(Path(temporary) / 'audit.sqlite3')
        try:
            db.execute(f'PRAGMA cache_size={-1024 * cache_mib}')
            db.execute('PRAGMA temp_store=FILE')
            db.executescript('''CREATE TABLE groups(split TEXT, name TEXT, PRIMARY KEY(split,name));
                CREATE TABLE expected(split TEXT, name TEXT, PRIMARY KEY(split,name));
                CREATE TABLE ids(id TEXT PRIMARY KEY); CREATE TABLE exact(digest TEXT PRIMARY KEY);
                CREATE TABLE hosts(host TEXT PRIMARY KEY, group_name TEXT, split TEXT);''')
            result = {}
            for split, entry in manifest['splits'].items():
                used, count, sources = 0, 0, Counter()
                with (folder / entry['path']).open(encoding='utf-8') as handle:
                    for line in handle:
                        row = json.loads(line)
                        text = row['texts']['en']
                        size = len(text.encode('utf-8'))
                        if hashlib.sha256(text.encode()).hexdigest() != row['id']:
                            raise ValueError('ID no corresponde al texto')
                        if not manifest['config']['min_document_bytes'] <= size <= manifest['config']['max_document_bytes']:
                            raise ValueError('Documento fuera de los límites declarados')
                        bucket = int(dolma_pilot.signature([manifest['config']['seed'], row['group']])[:8], 16) % 100
                        train = manifest['config']['split_percentages']['train']
                        signal = train + manifest['config']['split_percentages']['signal_dev']
                        assigned = 'train' if bucket < train else ('signal_dev' if bucket < signal else 'model_dev')
                        if assigned != split:
                            raise ValueError('Grupo asignado a un split distinto del protocolo')
                        host = db.execute('SELECT group_name,split FROM hosts WHERE host=?', (row['host'],)).fetchone()
                        if host and host != (row['group'], split):
                            raise ValueError('Host compartido con otra asignación')
                        db.execute('INSERT OR IGNORE INTO hosts VALUES (?,?,?)', (row['host'], row['group'], split))
                        db.execute('INSERT OR IGNORE INTO groups VALUES (?,?)', (split, row['group']))
                        try:
                            db.execute('INSERT INTO ids VALUES (?)', (row['id'],))
                            normalized = ' '.join(re.findall(r'\w+', text.casefold()))
                            db.execute('INSERT INTO exact VALUES (?)', (hashlib.sha256(normalized.encode()).hexdigest(),))
                        except sqlite3.IntegrityError as error:
                            raise ValueError('Copia exacta retenida en los splits') from error
                        used += size
                        count += 1
                        sources[row['source']] += 1
                        if count % 128 == 0:
                            db.commit()
                with (folder / entry['groups_file']).open(encoding='utf-8') as handle:
                    for line in handle:
                        db.execute('INSERT INTO expected VALUES (?,?)', (split, json.loads(line)))
                group_count = db.execute('SELECT COUNT(*) FROM groups WHERE split=?', (split,)).fetchone()[0]
                if (used != entry['bytes']['en'] or count != entry['fragments']
                        or group_count != entry['group_count'] or dict(sources) != entry['sources']):
                    raise ValueError('Conteos del manifiesto incompatibles')
                result[split] = {'bytes': used, 'documents': count, 'groups': group_count}
                db.commit()
            if db.execute('SELECT name FROM groups GROUP BY name HAVING COUNT(DISTINCT split)>1 LIMIT 1').fetchone():
                raise ValueError('Grupos compartidos entre splits')
            if (db.execute('SELECT * FROM groups EXCEPT SELECT * FROM expected LIMIT 1').fetchone()
                    or db.execute('SELECT * FROM expected EXCEPT SELECT * FROM groups LIMIT 1').fetchone()):
                raise ValueError('Archivos de grupos incompatibles')
            return {'format': FORMAT, 'splits': result, 'exact_duplicates': 0,
                    'shared_hosts': 0, 'shared_groups': 0, 'test_audited': False}
        finally:
            db.close()
