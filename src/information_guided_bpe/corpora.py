"""Preparación reproducible del primer corpus paralelo inglés–español.

OPUS Books v1 conserva las referencias a obras en el XML de alineamientos.
Se agrupa por autor (incluye obras, volúmenes y traducciones) antes de dividir.
Esto es una decisión conservadora del experimento chico, no del survey.
Los textos y manifiestos generados permanecen en data/, fuera de Git.
"""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

SOURCE = "https://object.pouta.csc.fi/OPUS-Books/v1/xml/"
SOURCE_CARD = "https://huggingface.co/datasets/Helsinki-NLP/opus_books"


def sha256(path: Path) -> str:
    """Identificar archivos sin cargarlos completos en memoria."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_books(directory: Path, source: str = SOURCE) -> dict:
    """Descargar archivos versionados con reemplazo solo al completar la descarga.

    Los hashes registran la instantánea local; no son una firma del proveedor.
    No extraemos rutas del ZIP al filesystem.
    """
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("en-es.xml.gz", "en.zip", "es.zip"):
        path = directory / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(source + name, timeout=120) as response, temporary.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            temporary.replace(path)
        files[name] = {"url": source + name, "sha256": sha256(path), "bytes": path.stat().st_size}
    return files


def _sentences(archive: zipfile.ZipFile, reference: str, corpus: str = "Books") -> dict[str, str]:
    """Reconstruir texto desde XML tokenizado: palabras unidas por un espacio.

    No se intenta recuperar la tipografía original. Esta normalización común
    se registra porque modifica puntuación/espacios y el denominador de BPB.
    Se excluye head; los metadatos incluidos por OPUS en body pueden persistir.
    """
    member = corpus + "/xml/" + reference.removesuffix(".gz")
    with archive.open(member) as source:
        root = ET.parse(source).getroot()
    body = root.find("body")
    if body is None:
        body = root
        head = root.find("head")
        if head is not None:
            root.remove(head)
    return {sentence.attrib["id"]: " ".join(
        "".join(word.itertext()) for word in sentence.findall(".//w")
    ) for sentence in body.findall(".//s")}


def read_parallel_books(directory: Path, links_per_fragment: int = 16) -> list[dict]:
    """Fragmentos alineados, con autor y obra retenidos para agrupar después.

    Se omiten enlaces vacíos y los que reutilizan una oración ya consumida.
    Se concatenan hasta 16 enlaces por fragmento para evitar usar cada oración
    aislada como documento. Los fragmentos cortos (<80 bytes por lado) se omiten.
    """
    if links_per_fragment < 1:
        raise ValueError("links_per_fragment debe ser positivo")
    records = []
    with gzip.open(directory / "en-es.xml.gz", "rb") as source:
        alignment = ET.parse(source).getroot()
    with zipfile.ZipFile(directory / "en.zip") as en_zip, zipfile.ZipFile(directory / "es.zip") as es_zip:
        for group in alignment.findall("linkGrp"):
            refs = {"en": group.attrib["fromDoc"], "es": group.attrib["toDoc"]}
            work = Path(refs["en"]).name.removesuffix(".xml.gz")
            sentences = {"en": _sentences(en_zip, refs["en"]), "es": _sentences(es_zip, refs["es"])}
            seen = {lang: set() for lang in refs}
            blocks = []
            for link in group.findall("link"):
                sides = link.attrib["xtargets"].split(";")
                ids = dict(zip(("en", "es"), (side.split() for side in sides)))
                if any(not ids[lang] or any(i not in sentences[lang] or i in seen[lang] for i in ids[lang]) for lang in refs):
                    continue
                for lang in refs:
                    seen[lang].update(ids[lang])
                blocks.append({lang: " ".join(sentences[lang][i] for i in ids[lang]) for lang in refs})
            for start in range(0, len(blocks), links_per_fragment):
                texts = {lang: "\n".join(b[lang] for b in blocks[start:start + links_per_fragment]) for lang in refs}
                if min(len(text.encode("utf-8")) for text in texts.values()) < 80:
                    continue
                records.append({"id": f"{work}:{start}", "group": work.split("-", 1)[0], "work": work, "texts": texts})
    return records


def read_parallel_globalvoices(directory: Path, config: dict, diagnostics=None) -> list[dict]:
    """Muestra determinista de artículos antes de fragmentar y dividir.

    Se conserva la referencia OPUS de cada artículo y sus traducciones. Para
    reducir artículos contemporáneos relacionados entre particiones, se agrupa
    además por mes de publicación inglés. No garantiza aislar todos los eventos,
    autores o duplicados aproximados: esa limitación se registra explícitamente.
    """
    if diagnostics is None:
        diagnostics = {}
    diagnostics["unreadable_article_pairs"] = []
    # Primero seleccionar referencias por hash, independiente de contenido,
    # idioma o métricas. Todas las variantes de un artículo seleccionado entran.
    with gzip.open(directory / "en-es.xml.gz", "rb") as source:
        refs = {group.attrib["fromDoc"] for _, group in ET.iterparse(source, events=("end",)) if group.tag == "linkGrp"}
    rank = lambda reference: hashlib.sha256(f"{config['seed']}:{reference}".encode()).digest()
    selected = set(sorted(refs, key=rank)[:config["max_articles"]])
    diagnostics.update(available_articles=len(refs), sampled_articles=len(selected))
    records = []
    with zipfile.ZipFile(directory / "en.zip") as en_zip, zipfile.ZipFile(directory / "es.zip") as es_zip:
        with gzip.open(directory / "en-es.xml.gz", "rb") as source:
            for _, group in ET.iterparse(source, events=("end",)):
                if group.tag != "linkGrp":
                    continue
                reference = group.attrib["fromDoc"]
                if reference not in selected:
                    group.clear()
                    continue
                references = {"en": reference, "es": group.attrib["toDoc"]}
                work = Path(reference).name.removesuffix(".xml.gz")
                month = work[:7]
                if len(month) != 7 or not month[:4].isdigit() or month[4] != "_" or not month[5:].isdigit():
                    raise ValueError("La referencia no contiene un mes de publicación válido")
                try:
                    sentences = {"en": _sentences(en_zip, reference, "GlobalVoices"),
                                 "es": _sentences(es_zip, references["es"], "GlobalVoices")}
                except (ET.ParseError, KeyError) as error:
                    # Hay XML vacíos/malformados en la fuente. Excluir el par
                    # completo, con razón y referencias en el manifiesto.
                    diagnostics["unreadable_article_pairs"].append({"references": references, "reason": str(error)})
                    group.clear()
                    continue
                seen = {lang: set() for lang in references}
                blocks = []
                for link in group.findall("link"):
                    ids = dict(zip(("en", "es"), (side.split() for side in link.attrib["xtargets"].split(";"))))
                    if any(not ids[lang] or any(i not in sentences[lang] or i in seen[lang] for i in ids[lang]) for lang in references):
                        continue
                    for lang in references:
                        seen[lang].update(ids[lang])
                    blocks.append({lang: " ".join(sentences[lang][i] for i in ids[lang]) for lang in references})
                width = config["links_per_fragment"]
                for start in range(0, len(blocks), width):
                    texts = {lang: "\n".join(block[lang] for block in blocks[start:start + width]) for lang in references}
                    if min(len(text.encode("utf-8")) for text in texts.values()) < 80:
                        continue
                    records.append({"id": f"{work}:{start}", "group": month, "work": work,
                                    "source_documents": references, "texts": texts})
                group.clear()
    return records


def grouped_split(records: list[dict], seed: int, validation_groups: int = 2) -> dict[str, list[dict]]:
    """Unir autores conectados por fragmentos idénticos antes de dividir.

    La igualdad se verifica sobre texto con espacios normalizados y casefold,
    en cualquiera de los idiomas. No es deduplicación aproximada: relaciones
    o paráfrasis que no compartan autor ni fragmento exacto pueden persistir.
    """
    parents = {record["group"]: record["group"] for record in records}

    def find(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    owners = {}
    for record in records:
        for lang, text in record["texts"].items():
            fingerprint = (lang, " ".join(text.casefold().split()))
            if fingerprint in owners:
                a, b = sorted((find(record["group"]), find(owners[fingerprint])))
                parents[b] = a
            owners[fingerprint] = record["group"]
    components = sorted({find(group) for group in parents})
    if not 0 < validation_groups < len(components):
        raise ValueError("Se requieren grupos suficientes para entrenamiento y validación")
    random.Random(seed).shuffle(components)
    heldout = set(components[:validation_groups])
    splits = {"train": [], "validation": []}
    # Deduplicar pares completos después de conectar los grupos relacionados.
    seen = set()
    for record in records:
        key = tuple((lang, " ".join(text.casefold().split())) for lang, text in sorted(record["texts"].items()))
        if key in seen:
            continue
        seen.add(key)
        split = "validation" if find(record["group"]) in heldout else "train"
        splits[split].append(record)
    return splits


def select_parallel(records: list[dict], max_bytes_per_language: int, seed: int) -> list[dict]:
    """Mismos IDs en ambos idiomas, sin superar el tope por idioma.

    Los totales entre idiomas pueden diferir. Dentro de cada idioma serán
    idénticos entre variantes porque se reutiliza este archivo preparado.
    """
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    totals = defaultdict(int)
    selected = []
    for record in ordered:
        sizes = {lang: len(text.encode("utf-8")) for lang, text in record["texts"].items()}
        if any(totals[lang] + size > max_bytes_per_language for lang, size in sizes.items()):
            continue
        selected.append(record)
        for lang, size in sizes.items():
            totals[lang] += size
    if not selected:
        raise ValueError("El presupuesto no permite seleccionar ningún fragmento")
    return selected


def prepare_books(directory: Path, config: dict, corpus: str = "Books") -> dict:
    """Guardar datos locales y manifiesto; verificar una preparación existente.

    Se falla si cambia la fuente o configuración para no reemplazar silenciosamente
    los documentos de una comparación ya iniciada.
    """
    source = SOURCE if corpus == "Books" else "https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/xml/"
    if corpus not in {"Books", "GlobalVoices"}:
        raise ValueError("Corpus no implementado")
    sources = download_books(directory, source)
    prepared = directory / config["name"]
    manifest_path = prepared / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config or manifest["sources"] != sources:
            raise ValueError("Cambió la preparación: usar otro nombre de dataset")
        for split, info in manifest["splits"].items():
            if sha256(prepared / f"{split}.jsonl") != info["sha256"]:
                raise ValueError("Cambió el contenido de una partición preparada")
        return manifest
    diagnostics = {}
    records = read_parallel_books(directory, config["links_per_fragment"]) if corpus == "Books" else read_parallel_globalvoices(directory, config, diagnostics)
    splits = grouped_split(records, config["seed"], config["validation_groups"])
    manifest = {"config": config, "sources": sources, "source_card": SOURCE_CARD if corpus == "Books" else "https://opus.nlpl.eu/datasets/GlobalVoices",
                "preparation_diagnostics": diagnostics,
                "normalization": "w unidos por espacio; enlaces unidos por salto de línea",
                "grouping": ("autor" if corpus == "Books" else "artículo/traducciones y mes de publicación inglés") + "; componentes conectados por fragmentos exactos normalizados",
                "limitations": "Sin deduplicación aproximada ni test; traducciones y época confunden el efecto del idioma. En noticias, los eventos/autores pueden cruzar meses.",
                "splits": {}}
    prepared.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        selected = select_parallel(records, config[f"{split}_max_bytes"], config["seed"])
        path = prepared / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
        manifest["splits"][split] = {
            "sha256": sha256(path), "fragments": len(selected),
            "groups_before_subsampling": sorted({r["group"] for r in records}),
            "groups": sorted({r["group"] for r in selected}),
            "works": sorted({r["work"] for r in selected}),
            "bytes": {lang: sum(len(r["texts"][lang].encode("utf-8")) for r in selected) for lang in ("en", "es")},
        }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
