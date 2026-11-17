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


def scale_config(config: dict, language: str, device: str) -> dict:
    """Configuración del runner de escala para los modelos chicos de un idioma (#38).

    Mismos hiperparámetros que el piloto Dolma (`scale_dolma_gpu_v1`), con el
    train, el desarrollo y los tokenizadores del idioma. `data_multiplier`
    multiplica `base_train_bytes`; el tokenizador es el mismo para todos los
    tamaños de train, así que el eje de poco texto varía solo lo que ve el modelo.
    """
    if language not in config["languages"]:
        raise ValueError("Idioma no declarado para entrenar: " + language)
    models = config["models"]
    axis = models["data_axis"]
    multipliers = sorted(set([models["main_multiplier"]] + (axis["multipliers"] if language in axis["languages"] else [])))
    return {"name": f"{config['name']}_{language}", "output_root": f"{models['output_root']}/{language}",
            "train_path": f"{config['root']}/{language}/train.jsonl", "dev_path": f"{config['root']}/{language}/model_dev.jsonl",
            "language": "en", "pretokenization": config["tokenizers"]["pretokenization"],
            "tokenizer_dir": f"{models['tokenizer_root']}/{language}", "base_train_bytes": models["base_train_bytes"],
            "epochs": 1, "device": device, **models["training"],
            "grids": [{"name": "multilingual", "vocab_sizes": [models["vocabulary_size"]], "models": [models["model"]],
                       "pair_vocab_with_model": False, "data_multipliers": multipliers, "rules": models["rules"],
                       "seeds": models["seeds"]}]}


def model_rows(root: Path, config: dict, language: str, output_root: str | None = None) -> list[dict]:
    """Una fila por celda entrenada de un idioma, leída de `result.json`; las celdas sin terminar se omiten.

    `output_root` permite leer otra carpeta de celdas, como la del control al azar.
    """
    rows = []
    for path in sorted((root / (output_root or f"{config['models']['output_root']}/{language}")).glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        cell, metrics = result["cell"], result["metrics"]
        rows.append({"language": language, "multiplier": cell["data_multiplier"], "rule": cell["rule"],
                     "seed": cell["model_seed"], "bpb": metrics["bpb"], "tokens": metrics["tokens"],
                     "bytes": metrics["bytes"], "loss_cv": metrics["loss_cv"], "train_bytes": result["train_bytes_actual"],
                     "train_seconds": result["train"]["train_seconds"], "dev_sha256": result["provenance"]["inputs"]["dev"],
                     "directory": path.parent})
    return rows


def paired_ratio(root: Path, config: dict, language: str, multiplier: int, variant: str = "information",
                 variant_root: str | None = None, baseline: str | None = None, baseline_root: str | None = None) -> dict:
    """Razón de bits variante/base en `model_dev`, apareada por semilla y remuestreada por grupo.

    Ambas reglas se evalúan sobre los mismos documentos y bytes, así que la razón
    de bits es la razón de BPB. Los bits por documento se suman por grupo (host)
    antes del bootstrap: la unidad independiente es el sitio, no el documento.
    Exige las mismas semillas, el mismo desarrollo y los mismos grupos en ambas reglas.
    `variant_root` y `baseline_root` leen esa regla de otra carpeta de celdas (control
    al azar) y `baseline` cambia la regla de referencia, que por defecto es la del protocolo.
    """
    import numpy as np
    from . import bootstrap

    analysis = config["models"]["analysis"]
    baseline = baseline or analysis["baseline"]
    by_rule = {rule: {row["seed"]: row for row in model_rows(root, config, language, folder)
                      if row["rule"] == rule and row["multiplier"] == multiplier}
               for rule, folder in ((variant, variant_root), (baseline, baseline_root))}
    seeds = sorted(by_rule[variant])
    if not seeds or seeds != sorted(by_rule[baseline]):
        raise ValueError(f"Semillas no apareadas en {language} x{multiplier}")
    matrices, reference = {}, None
    for rule, cells in by_rule.items():
        matrix = []
        for seed in seeds:
            data = np.load(cells[seed]["directory"] / "doc_bits.npz")
            key = (cells[seed]["dev_sha256"], data["bytes"].tolist(), data["group"].tolist())
            reference = reference or key
            if key != reference:
                raise ValueError(f"Desarrollo distinto entre celdas de {language} x{multiplier}")
            names, index = np.unique(data["group"], return_inverse=True)
            matrix.append(np.bincount(index, weights=data["bits"], minlength=len(names)))
        matrices[rule] = np.array(matrix)
    result = bootstrap.assess_ratio(matrices[variant], matrices[baseline], **analysis["bootstrap"])
    tokens = {rule: {cells[seed]["tokens"] for seed in seeds} for rule, cells in by_rule.items()}
    if any(len(values) != 1 for values in tokens.values()):
        raise ValueError("La cantidad de tokens del desarrollo no debe depender de la semilla")
    result.update(language=language, multiplier=multiplier, seeds=seeds,
                  token_ratio=tokens[variant].pop() / tokens[baseline].pop(),
                  bpb={rule: float(np.mean([cells[seed]["bpb"] for seed in seeds])) for rule, cells in by_rule.items()})
    return result


def character_split_share(tokenizer, documents, pretokenization: str = "gpt2") -> float:
    """Fracción de fronteras entre tokens, dentro de un bloque, que caen dentro de un carácter UTF-8.

    Una frontera está dentro de un carácter si el byte siguiente es de continuación (10xxxxxx).
    En texto ASCII vale cero; mide si una regla parte letras de dos o más bytes.
    """
    cache, inside, total = {}, 0, 0
    for text in documents:
        for part in pretokenize(text, pretokenization):
            if part not in cache:
                ids, position, bad = tokenizer.encode_part(part), 0, 0
                for piece in ids[:-1]:
                    position += len(tokenizer.vocabulary[piece])
                    bad += (part[position] & 0xC0) == 0x80
                cache[part] = (bad, max(0, len(ids) - 1))
            inside += cache[part][0]
            total += cache[part][1]
    return inside / total if total else 0.0


def control_scale_config(root: Path, config: dict, language: str, tokenizer_seed: int, device: str) -> dict:
    """Configuración del runner para el control con tokenizador al azar dentro del filtro de ahorro.

    El runner busca `<regla>_<tamaño>.json`; se prepara una carpeta por semilla del
    tokenizador con el archivo del control bajo el nombre `random_<tamaño>.json`.
    """
    import shutil

    models = config["models"]
    control = models["random_control"]
    if language not in control["languages"] or tokenizer_seed not in control["tokenizer_seeds"]:
        raise ValueError("Control no declarado para ese idioma o semilla")
    size = models["vocabulary_size"]
    output_root = f"{control['output_root']}/{language}/random_s{tokenizer_seed}"
    folder = root / output_root / "_tokenizer"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / control["tokenizer_root"] / language / f"random_s{tokenizer_seed}_{size}.json", folder / f"random_{size}.json")
    settings = scale_config(config, language, device)
    settings.update(name=f"{settings['name']}_random_s{tokenizer_seed}", output_root=output_root, tokenizer_dir=f"{output_root}/_tokenizer")
    settings["grids"][0].update(rules=["random"], data_multipliers=control["multipliers"])
    return settings
