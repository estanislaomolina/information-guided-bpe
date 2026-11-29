"""Cruce de copias entre las fuentes reservadas y el corpus preparado (#31).

`dolma_disk.audit` verifica los archivos finales, pero no abre las fuentes reservadas
del manifiesto (`wiki`, `pes2o`, `redpajama-stackexchange`, `wikiref_megawika`), que son
las candidatas a test final. Antes de usarlas hace falta saber cuántos de sus documentos
tienen copia (exacta o casi) en train o en los desarrollos. Este módulo lo mide **sin
entrenar ni evaluar modelos y sin calcular ninguna pérdida**.

Es una apertura limitada de las reservas: se leen sus textos para firmarlos y se registran
solo conteos, identificadores y hashes (nunca texto). Exige una autorización explícita
(`authorization`), que queda escrita en el informe; **autorizarla es una decisión del
equipo**, no del código. Si el cruce obliga a excluir documentos, el test que salga de acá
es otro corpus y debe versionarse y registrarse en el ledger (`partition_ledger`) a
mano: este módulo no modifica el ledger.

**Mismo procedimiento que la preparación.** Se reproduce la firma de `dolma_disk._cluster`
(que la lleva embebida y no es reutilizable como función): palabras `\\w+` en minúsculas
plegadas, copia exacta por SHA-256 del texto normalizado, 5-gramas de palabras con
BLAKE2b de 8 bytes, muestra de los `max_shingles` menores, MinHash con coeficientes de la
semilla del manifiesto y bandas, y Jaccard de las muestras >= `near_jaccard`. Todos los
parámetros salen del manifiesto del corpus. La equivalencia de firmas con las que guardó
`dolma_disk` se comprueba en el notebook 27 sobre un corpus pequeño preparado con
`dolma_disk.prepare`. Se reutilizan de `dolma_disk` la validación del manifiesto, la
verificación de hashes de los archivos y el lector de prefijos gzip.

**Qué detecta y qué no.**
- Copias exactas tras normalizar: detección completa.
- Copias aproximadas: con bandas, la probabilidad de que un par con Jaccard `J` llegue a ser
  candidato es `1 - (1 - J^r)^b` (r filas por banda, b bandas; `candidate_probability`). Con los
  parámetros del manifiesto (16 permutaciones, 4 bandas) y Jaccard 0,85 es ~95 %; con 0,5, ~23 %. La
  búsqueda **no es exhaustiva**: parafraseos, traducciones o fragmentos recortados pueden pasar.
- Solapamiento de hosts: solo si el registro de la reserva trae `metadata.url`; wiki y
  stackexchange suelen no traerla o ya fueron excluidos como hosts del train.
- No evalúa contaminación semántica ni de contenidos citados parcialmente.

Se guarda un espacio de trabajo SQLite (solo firmas por bandas, offsets y hashes; sin textos) y
el índice es reanudable. Solo NumPy y la biblioteca estándar.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlsplit

import numpy as np

from . import dolma_disk

REPORT_FORMAT = "reserve_overlap_v1"


def candidate_probability(jaccard: float, bands: int, permutations: int) -> float:
    """Probabilidad de que dos firmas con ese Jaccard compartan al menos una banda."""
    if bands < 1 or permutations % bands or not 0 <= jaccard <= 1:
        raise ValueError("Bandas y permutaciones inválidas o Jaccard fuera de [0, 1]")
    rows = permutations // bands
    return 1.0 - (1.0 - jaccard ** rows) ** bands


class Signer:
    """Firma de un texto con los parámetros y el procedimiento de `dolma_disk._cluster`."""

    def __init__(self, config: dict):
        self.seed = config["seed"]
        self.permutations = config["minhash_permutations"]
        self.bands = config["minhash_bands"]
        self.near = config["near_jaccard"]
        self.max_shingles = config["max_shingles"]
        self.width = self.permutations // self.bands
        rng = np.random.default_rng(self.seed)
        self.coefficients = rng.integers(1, 2**32, size=(self.permutations, 2), dtype=np.uint64)

    def sign(self, text: str) -> dict:
        """`exact`, `sample` (conjunto de hashes o vacío), `keys` (banda, firma) y `words`."""
        words = re.findall(r"\w+", text.casefold())
        exact = hashlib.sha256(" ".join(words).encode()).hexdigest()
        shingles = {int.from_bytes(hashlib.blake2b(" ".join(words[i:i + 5]).encode(), digest_size=8).digest(), "big")
                    for i in range(max(0, len(words) - 4))}
        sample = set(sorted(shingles)[:self.max_shingles])
        keys = []
        if sample:
            values = np.array(sorted(sample), dtype=np.uint64)
            with np.errstate(over="ignore"):
                mins = np.min(self.coefficients[:, 0, None] * values[None, :] + self.coefficients[:, 1, None], axis=1)
            keys = [(i, np.asarray(mins[i * self.width:(i + 1) * self.width], dtype=">u8").tobytes())
                    for i in range(self.bands)]
        return {"exact": exact, "sample": sample, "keys": keys, "words": len(words)}


def sample_bytes(sample: set) -> bytes:
    """Serialización de la muestra idéntica a la de `retained.sample` en `dolma_disk`."""
    return np.array(sorted(sample), dtype=">u8").tobytes()


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def _open_db(path: Path, identity: dict):
    db = sqlite3.connect(path)
    db.execute("PRAGMA temp_store=FILE")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS docs(doc_no INTEGER PRIMARY KEY, split TEXT, offset INTEGER, doc_id TEXT);
        CREATE TABLE IF NOT EXISTS exact(digest TEXT PRIMARY KEY, doc_no INTEGER);
        CREATE TABLE IF NOT EXISTS buckets(band INTEGER, signature BLOB, doc_no INTEGER,
            PRIMARY KEY(band, signature, doc_no)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS hosts(host TEXT PRIMARY KEY, split TEXT);
        CREATE TABLE IF NOT EXISTS done_sources(name TEXT PRIMARY KEY, stats TEXT);
    """)
    row = db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
    if row and json.loads(row[0]) != identity:
        db.close()
        raise ValueError("El espacio de trabajo corresponde a otro corpus o a otros parámetros: usar otra carpeta")
    if not row:
        db.execute("INSERT INTO meta VALUES ('identity', ?)", (json.dumps(identity, sort_keys=True),))
        db.commit()
    return db


def _meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def _set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps(value, sort_keys=True)))


def _sign_index_batch(batch, config):
    """Firmar un lote fuera del escritor SQLite; salida ordenada y sin texto."""
    signer = Signer(config)
    result = []
    for offset, line in batch:
        row = json.loads(line)
        sign = signer.sign(row["texts"]["en"])
        result.append((offset, len(line), row["id"], row.get("host"), sign["exact"], sign["keys"]))
    return result


def index_prepared(db, folder: Path, manifest: dict, signer: Signer, splits, *, batch_size: int = 256,
                   should_stop=None, workers: int = 1) -> dict:
    """Indexar en orden con firma paralela opcional y un único escritor SQLite.

    Solo se confirma un lote después de escribirlo completamente; el offset
    guardado corresponde al último registro confirmado, no a lectura adelantada.
    El reparto no modifica firmas, orden ni selección. La cola tiene a lo sumo
    dos lotes por worker. Cambiar workers al retomar no cambia la identidad.
    """
    from concurrent.futures import ProcessPoolExecutor
    from collections import deque
    import multiprocessing
    if type(workers) is not int or workers < 1 or batch_size < 1:
        raise ValueError("Workers y tamaño de lote positivos")
    sign_config = {key: manifest["config"][key] for key in
                   ("seed", "minhash_permutations", "minhash_bands", "near_jaccard", "max_shingles")}
    counts = {}
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    try:
        for split in splits:
            entry = manifest["splits"][split]
            path = folder / entry["path"]
            position = _meta(db, f"index_offset:{split}", 0)
            if _meta(db, f"index_done:{split}", False):
                counts[split] = _meta(db, f"index_count:{split}")
                continue
            count = _meta(db, f"index_count:{split}", 0)
            with path.open("rb") as handle:
                handle.seek(position)
                def batches():
                    offset = position
                    while True:
                        batch = []
                        for _ in range(batch_size):
                            line = handle.readline()
                            if not line:
                                break
                            batch.append((offset, line))
                            offset += len(line)
                        if not batch:
                            return
                        yield batch
                def signed():
                    if executor is None:
                        for batch in batches():
                            yield _sign_index_batch(batch, sign_config)
                    else:
                        iterator = iter(batches())
                        pending = deque()
                        for _ in range(2 * workers):
                            batch = next(iterator, None)
                            if batch is None:
                                break
                            pending.append(executor.submit(_sign_index_batch, batch, sign_config))
                        while pending:
                            yield pending.popleft().result()
                            batch = next(iterator, None)
                            if batch is not None:
                                pending.append(executor.submit(_sign_index_batch, batch, sign_config))
                for batch in signed():
                    for offset, length, doc_id, host, exact, keys in batch:
                        doc_no = db.execute("INSERT INTO docs(split,offset,doc_id) VALUES (?,?,?)", (split, offset, doc_id)).lastrowid
                        db.execute("INSERT OR IGNORE INTO exact VALUES (?,?)", (exact, doc_no))
                        db.executemany("INSERT OR IGNORE INTO buckets VALUES (?,?,?)", [(band, key, doc_no) for band, key in keys])
                        if host:
                            db.execute("INSERT OR IGNORE INTO hosts VALUES (?,?)", (host, split))
                        position = offset + length
                        count += 1
                    _set_meta(db, f"index_offset:{split}", position)
                    _set_meta(db, f"index_count:{split}", count)
                    db.commit()
                    if count % 65536 == 0:
                        print(f"Índice de reservas: {split} {count} documentos", flush=True)
                    if should_stop is not None and should_stop(split, count):
                        raise InterruptedError(f"Indexación interrumpida en {split}: {count} documentos")
            _set_meta(db, f"index_done:{split}", True)
            db.commit()
            if count != entry["fragments"]:
                raise ValueError(f"{split}: se indexaron {count} documentos y el manifiesto declara {entry['fragments']}")
            counts[split] = count
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    return counts


def iter_reserve_rows(path: Path, *, limit_bytes: int, max_record_bytes: int = 16 << 20):
    """Filas JSON de una reserva: `.jsonl`, `.jsonl.gz` o prefijo gzip (`.gz.prefix`).

    Los prefijos usan `dolma_disk.iter_prefix_lines`, que descarta solo la cola sin salto de
    línea y falla si se supera el límite de descompresión (no filtra documentos en silencio).
    """
    path = Path(path)
    if path.name.endswith(".prefix"):
        yield from (json.loads(line) for line in dolma_disk.iter_prefix_lines(path, limit_bytes, {}, max_record_bytes=max_record_bytes))
    elif path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
    else:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def _host(row) -> str | None:
    url = (row.get("metadata") or {}).get("url") if isinstance(row.get("metadata"), dict) else None
    url = url or row.get("url")
    if not url:
        return None
    try:
        return (urlsplit(url).hostname or "").lower().removeprefix("www.") or None
    except ValueError:
        return None


def scan_reserve(db, folder: Path, signer: Signer, source: str, path: Path, hits_handle, *, limit_bytes: int,
                 max_record_bytes: int = 16 << 20, min_bytes: int = 0) -> dict:
    """Cruza una reserva con el índice y escribe los aciertos (sin texto) en `hits_handle`."""
    handles, stats = {}, {"documents_scanned": 0, "documents_audited": 0, "documents_without_text": 0,
                          "too_few_words": 0, "exact_hits": 0, "near_hits": 0, "host_hits": 0,
                          "hits_by_split": {}, "documents_with_any_hit": 0}
    manifest = _meta(db, "manifest_splits")
    try:
        for number, row in enumerate(iter_reserve_rows(path, limit_bytes=limit_bytes, max_record_bytes=max_record_bytes), 1):
            stats["documents_scanned"] += 1
            text = row.get("text")
            if not isinstance(text, str) or len(text.encode("utf-8")) < min_bytes or not text.strip():
                stats["documents_without_text"] += 1
                continue
            reserve_id = str(row.get("id", number))
            sign = signer.sign(text)
            stats["documents_audited"] += 1
            hit = None
            found = db.execute("SELECT d.split,d.doc_id FROM exact e JOIN docs d ON d.doc_no=e.doc_no WHERE e.digest=?",
                               (sign["exact"],)).fetchone()
            if found:
                hit = {"kind": "exact", "split": found[0], "prepared_id": found[1], "jaccard": 1.0}
                stats["exact_hits"] += 1
            elif not sign["sample"]:
                stats["too_few_words"] += 1
            else:
                db.execute("CREATE TEMP TABLE IF NOT EXISTS current_keys(band INTEGER, signature BLOB)")
                db.execute("DELETE FROM current_keys")
                db.executemany("INSERT INTO current_keys VALUES (?,?)", sign["keys"])
                best = None
                for (doc_no,) in db.execute("SELECT DISTINCT b.doc_no FROM buckets b JOIN current_keys k "
                                            "ON b.band=k.band AND b.signature=k.signature ORDER BY b.doc_no").fetchall():
                    split, offset, doc_id = db.execute("SELECT split,offset,doc_id FROM docs WHERE doc_no=?", (doc_no,)).fetchone()
                    if split not in handles:
                        handles[split] = (folder / manifest[split]["path"]).open("rb")
                    handles[split].seek(offset)
                    other = signer.sign(json.loads(handles[split].readline())["texts"]["en"])["sample"]
                    value = jaccard(sign["sample"], other)
                    if value >= signer.near and (best is None or value > best["jaccard"]):
                        best = {"kind": "near", "split": split, "prepared_id": doc_id, "jaccard": round(value, 6)}
                if best:
                    hit = best
                    stats["near_hits"] += 1
            host = _host(row)
            host_split = db.execute("SELECT split FROM hosts WHERE host=?", (host,)).fetchone() if host else None
            if host_split:
                stats["host_hits"] += 1
            if hit or host_split:
                stats["documents_with_any_hit"] += 1
                if hit:
                    stats["hits_by_split"][hit["split"]] = stats["hits_by_split"].get(hit["split"], 0) + 1
                hits_handle.write(json.dumps({"source": source, "reserve_id": reserve_id,
                                              **(hit or {"kind": "host_only"}),
                                              "host_split": host_split[0] if host_split else None}, ensure_ascii=False) + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    audited = stats["documents_audited"]
    stats["hit_rate"] = stats["documents_with_any_hit"] / audited if audited else None
    return stats


def audit_reserves(prepared: Path, reserves: dict, output: Path, *, authorization: str, splits=("train", "signal_dev", "model_dev"),
                   limit_bytes: int | None = None, batch_size: int = 256, max_record_bytes: int = 16 << 20,
                   min_bytes: int = 0, should_stop=None, workers: int = 1) -> dict:
    """Cruce completo. Devuelve el informe (también escrito en `output/reserve_overlap_report.json`).

    `prepared`: carpeta con `manifest.json` y los splits de `dolma_disk.prepare`.
    `reserves`: `{nombre_de_fuente: ruta}` con `.jsonl`, `.jsonl.gz` o prefijos `.gz.prefix`.
    `authorization`: quién y cuándo autorizó la apertura limitada (obligatorio y registrado).
    `limit_bytes`: tope de descompresión por prefijo (por defecto `max_decompressed_bytes_per_source` del manifiesto).
    """
    if not isinstance(authorization, str) or len(authorization.strip()) < 8:
        raise ValueError("Declarar la autorización de la apertura limitada (quién y cuándo) antes de leer las reservas")
    if (type(workers) is not int or workers < 1 or type(batch_size) is not int or batch_size < 1
            or type(min_bytes) is not int or min_bytes < 0
            or (limit_bytes is not None and (type(limit_bytes) is not int or limit_bytes < 1))):
        raise ValueError("Workers/lotes/límites positivos y min_bytes no negativo")
    code_identity = {name: dolma_disk.sha(Path(__file__).parent / name)
                     for name in ("reserve_overlap.py", "dolma_disk.py")}
    prepared, output = Path(prepared), Path(output)
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != dolma_disk.FORMAT:
        raise ValueError("Formato de manifiesto no reconocido")
    if not set(splits) <= set(dolma_disk.SPLITS) or "train" not in splits:
        raise ValueError("Indexar al menos train y solo splits conocidos")
    config = manifest["config"]
    dolma_disk._validate(config)
    dolma_disk._verify_files(prepared, manifest)
    declared = set(manifest.get("reserved_sources", []))
    unknown = sorted(set(reserves) - declared)
    if unknown:
        raise ValueError(f"Fuentes que no figuran como reservadas en el manifiesto: {unknown}")
    limit_bytes = limit_bytes or config["max_decompressed_bytes_per_source"]
    output.mkdir(parents=True, exist_ok=True)
    signer = Signer(config)
    # Una reserva o filtro distinto no puede reutilizar resultados anteriores
    # solo por coincidir el nombre de la fuente. Fijar identidad antes del cruce.
    source_identity = {name: {"sha256": dolma_disk.sha(Path(path)),
                              "bytes": Path(path).stat().st_size}
                       for name, path in sorted(reserves.items())}
    identity = {"manifest_sha256": hashlib.sha256((prepared / "manifest.json").read_bytes()).hexdigest(),
                "splits": sorted(splits), "format": REPORT_FORMAT,
                "sources": source_identity, "limit_bytes": limit_bytes,
                "min_bytes": min_bytes, "max_record_bytes": max_record_bytes}
    started = time.time()
    db = _open_db(output / "overlap_workspace.sqlite3", identity)
    try:
        _set_meta(db, "manifest_splits", {s: manifest["splits"][s] for s in manifest["splits"]})
        indexed = index_prepared(db, prepared, manifest, signer, splits, batch_size=batch_size, should_stop=should_stop, workers=workers)
        sources = {}
        for name in sorted(reserves):
            done = db.execute("SELECT stats FROM done_sources WHERE name=?", (name,)).fetchone()
            hits_path = output / f"hits_{name}.jsonl"
            if done:
                sources[name] = json.loads(done[0])
                continue
            path = Path(reserves[name])
            with hits_path.open("w", encoding="utf-8") as handle:
                stats = scan_reserve(db, prepared, signer, name, path, handle, limit_bytes=limit_bytes,
                                     max_record_bytes=max_record_bytes, min_bytes=min_bytes)
            stats.update(input=path.name, input_sha256=dolma_disk.sha(path), input_bytes=path.stat().st_size,
                         hits_file=hits_path.name, hits_sha256=dolma_disk.sha(hits_path))
            db.execute("INSERT OR REPLACE INTO done_sources VALUES (?,?)", (name, json.dumps(stats)))
            db.commit()
            sources[name] = stats
    finally:
        db.close()
    report = {"format": REPORT_FORMAT, "authorization": authorization.strip(),
              "code_sha256": code_identity,
              "manifest_sha256": identity["manifest_sha256"], "corpus": manifest.get("corpus"), "splits_indexed": indexed,
              "method": {"normalization": "palabras \\w+ en minúsculas plegadas", "exact": "SHA-256 del texto normalizado",
                         "shingle_words": 5, "near_jaccard": config["near_jaccard"], "max_shingles": config["max_shingles"],
                         "minhash_permutations": config["minhash_permutations"], "minhash_bands": config["minhash_bands"],
                         "seed": config["seed"],
                         "candidate_probability_at_threshold": candidate_probability(
                             config["near_jaccard"], config["minhash_bands"], config["minhash_permutations"]),
                         "exhaustive": False},
              "sources": sources, "losses_computed": False, "models_evaluated": False,
              "ledger_note": "Este informe no modifica configs/partition_ledger.json; registrar la apertura limitada a mano.",
              "seconds": round(time.time() - started, 1)}
    (output / "reserve_overlap_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                         encoding="utf-8")
    return report
