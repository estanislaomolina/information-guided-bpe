"""Corpus por idioma para la extensión multilingüe (#37), con el preparador de Dolma.

Fuente: C4 multilingüe (`allenai/c4`, ODC-BY), que trae texto y URL por
documento. Cada idioma se prepara por separado, en su propia carpeta, con las
mismas reglas que el corpus inglés: grupos por host y copias detectadas antes
del split. No toca el corpus principal ni abre ninguna partición de test.

Decisión operativa, no del survey: la comparación es dentro de cada idioma
(mismas particiones para todas las reglas); el BPB bruto no es comparable
entre idiomas porque cambian los bytes por carácter y el contenido.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import unicodedata

from . import dolma_disk, dolma_pilot
from .pretokenization import pretokenize

BASE_URL = "https://huggingface.co/datasets/allenai/c4/resolve/main/"


def select_language_shards(listing: list[str], language: str, count: int, seed: int) -> list[dict]:
    """Elegir `count` shards de entrenamiento de un idioma por hash de (semilla, nombre).

    `listing` son las rutas del repositorio. No depende de su orden ni toma los
    primeros shards. Los archivos de validación de C4 no se usan.
    """
    prefix = f"multilingual/c4-{language}.tfrecord-"
    pool = sorted((name for name in set(listing) if name.startswith(prefix) and name.endswith(".json.gz")),
                  key=lambda name: dolma_pilot.signature([seed, name]))
    if not 1 <= count <= len(pool):
        raise ValueError(f"Cuota inválida para {language}: {count} de {len(pool)} shards")
    chosen = []
    for name in pool[:count]:
        index = name.split("tfrecord-")[1].split("-of-")[0]
        chosen.append({"name": f"c4_{language.replace('-', '_')}_{index}", "url": BASE_URL + name})
    return sorted(chosen, key=lambda source: source["name"])


def language_config(config: dict, language: str) -> dict:
    """Configuración del preparador para un idioma: los parámetros comunes más sus fuentes y carpeta."""
    declared = {**config["languages"], **config.get("diagnostic_languages", {})}
    if language not in declared:
        raise ValueError("Idioma no declarado: " + language)
    entry = declared[language]
    result = {key: value for key, value in config["common"].items()}
    result.update(name=f"{config['name']}_{language}", root=f"{config['root']}/{language}", language=language,
                  sources=entry["sources"], url_list=config["listing"], url_list_sha256=config["listing_sha256"],
                  record_format="c4", reserved_sources=config["reserved_sources"])
    dolma_disk._validate(result)
    return result


def prepare_language(root: Path, config: dict, language: str) -> dict:
    """Descargar prefijos acotados, preparar y auditar un idioma. Devuelve manifiesto y auditoría.

    La descarga exige respuesta parcial con el tamaño pedido y es reanudable por
    recibos; la preparación es la de `dolma_disk`. No calcula ninguna métrica.
    """
    root = Path(root)
    settings = language_config(config, language)
    dolma_pilot.download(root, settings)
    manifest = dolma_disk.prepare(root, settings)
    return {"manifest": manifest, "audit": dolma_disk.audit(root / settings["root"])}


def text_profile(documents) -> dict:
    """Perfil descriptivo de un conjunto de textos: bytes por carácter, escritura y bloques.

    La escritura se toma del nombre Unicode de cada letra (LATIN, CYRILLIC, ...).
    Describe el corpus; no es un detector de idioma ni valida la etiqueta de C4.
    """
    total_bytes = total_chars = blocks = block_bytes = long_bytes = 0
    scripts: Counter = Counter()
    types: Counter = Counter()
    for text in documents:
        total_bytes += len(text.encode("utf-8"))
        total_chars += len(text)
        for char in text:
            if char.isalpha():
                scripts[unicodedata.name(char, "DESCONOCIDO").split(" ")[0]] += 1
        parts = pretokenize(text, "gpt2")
        if b"".join(parts) != text.encode("utf-8"):
            raise AssertionError("La pretokenización no conserva los bytes del texto")
        blocks += len(parts)
        block_bytes += sum(len(part) for part in parts)
        long_bytes += sum(len(part) for part in parts if len(part) > 32)
        types.update(parts)
    letters = sum(scripts.values())
    if not total_chars or not letters or not blocks:
        raise ValueError("Se requiere texto con letras")
    main_script, main_count = scripts.most_common(1)[0]
    return {"bytes": total_bytes, "characters": total_chars, "bytes_per_character": total_bytes / total_chars,
            "main_script": main_script, "main_script_share": main_count / letters,
            "blocks": blocks, "bytes_per_block": block_bytes / blocks, "block_types": len(types),
            "types_per_thousand_blocks": 1000 * len(types) / blocks,
            "share_bytes_in_long_blocks": long_bytes / block_bytes,
            "share_blocks_seen_once": sum(1 for count in types.values() if count == 1) / blocks}


def read_texts(path: Path, language: str = "en", limit: int | None = None) -> list[str]:
    """Textos de un JSONL preparado (el campo de texto se llama `en` por formato, sea cual sea el idioma)."""
    texts, used = [], 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["texts"][language]
            used += len(text.encode("utf-8"))
            if limit is not None and used > limit:
                break
            texts.append(text)
    return texts


def download_diagnostic(root: Path, config: dict, language: str) -> list[str]:
    """Bajar los prefijos de un idioma de diagnóstico y devolver sus textos, sin prepararlo como corpus.

    Para idiomas que quedan fuera del experimento: solo se describe cómo los
    parte la pretokenización. Se aplican los mismos límites de tamaño por documento.
    """
    root = Path(root)
    settings = language_config(config, language)
    dolma_pilot.download(root, settings)
    texts = []
    for source in settings["sources"]:
        path = root / settings["root"] / "raw" / (source["name"] + ".gz.prefix")
        for line in dolma_disk.iter_prefix_lines(path, settings["max_decompressed_bytes_per_source"], {}):
            text = json.loads(line)["text"]
            if settings["min_document_bytes"] <= len(text.encode("utf-8")) <= settings["max_document_bytes"]:
                texts.append(text)
    return texts
