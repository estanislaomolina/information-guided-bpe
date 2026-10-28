"""Particiones de la iteración 2 con reserva de grupos no expuestos en v1.

La reserva no se selecciona por contenido ni métricas. Se excluyen de ella
todos los grupos realmente usados en train/validación anteriores. La lectura
del XML para preparar particiones no se confunde con exposición al modelo.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from .corpora import download_books, read_parallel_books, read_parallel_globalvoices, select_parallel, sha256


def connected_records(records):
    """Conservar el componente canónico en cada registro, también para cross-fit.

    Así no se pierde una relación entre grupos si el fragmento que los conectó
    queda fuera después del submuestreo por presupuesto.
    """
    parents = {r["group"]: r["group"] for r in records}

    def find(g):
        while parents[g] != g:
            parents[g] = parents[parents[g]]
            g = parents[g]
        return g

    owners = {}
    for record in records:
        for lang, text in record["texts"].items():
            key = (lang, " ".join(text.casefold().split()))
            if key in owners:
                a, b = sorted((find(record["group"]), find(owners[key])))
                parents[b] = a
            owners[key] = record["group"]
    result, seen = [], set()
    related = defaultdict(set)
    for group in parents:
        related[find(group)].add(group)
    for record in records:
        fingerprint = tuple((lang, " ".join(text.casefold().split())) for lang, text in sorted(record["texts"].items()))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        component = find(record["group"])
        result.append({**record, "original_group": record["group"], "group": component,
                       "related_original_groups": sorted(related[component])})
    return result


def split_iteration(records, exposed_groups, config, corpus):
    """Cuatro particiones por componente antes de limitar bytes.

    Un componente solo es elegible para reserva si ninguno de sus grupos
    originales fue expuesto. No se transfieren datos de reserva a desarrollo.
    """
    records = connected_records(records)
    members = defaultdict(set)
    for record in records:
        # Un grupo con solo copias puede desaparecer al deduplicar, pero su
        # exposición previa debe seguir excluyendo a todo el componente.
        members[record["group"]].update(record["related_original_groups"])
    ordered = sorted(members)
    random.Random(config["split_seed"]).shuffle(ordered)
    eligible = [g for g in ordered if not members[g] & set(exposed_groups)]
    settings = config[corpus]
    count = settings["confirmation_groups"]
    if len(eligible) < count:
        raise ValueError(f"{corpus}: solo hay {len(eligible)} grupos nuevos para {count} reservados")
    confirmation = set(eligible[:count])
    remaining = [g for g in ordered if g not in confirmation]
    signal_count, model_count = settings["signal_dev_groups"], settings["model_dev_groups"]
    if len(remaining) <= signal_count + model_count:
        raise ValueError("No hay suficientes grupos para train y desarrollo")
    signal = set(remaining[:signal_count])
    model = set(remaining[signal_count:signal_count + model_count])
    splits = {s: [] for s in ("train", "signal_dev", "model_dev", "confirmation")}
    for record in records:
        group = record["group"]
        split = "confirmation" if group in confirmation else "signal_dev" if group in signal else "model_dev" if group in model else "train"
        # Este campo solo se necesita para decidir elegibilidad. Conservar el
        # esquema serializado previo y el grupo canónico usado por cross-fit.
        splits[split].append({k: v for k, v in record.items() if k != "related_original_groups"})
    return splits


def prepare_iteration(root: Path, config: dict, corpus: str):
    """Preparar/verificar archivos locales sin entregar textos de reserva al runner.

    El manifiesto registra hashes/tamaños de reserva; no sus métricas. Los
    contenidos de confirmation solo se abren mediante una fase posterior.
    """
    base = root / "data" / ("opus_books" if corpus == "Books" else "opus_globalvoices")
    directory = base / config["experiment"]
    path = directory / "manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["config"] != config["data"]:
            raise ValueError("Cambió la preparación; usar otro experiment")
        for split, info in manifest["splits"].items():
            if sha256(directory / f"{split}.jsonl") != info["sha256"]:
                raise ValueError("Cambió una partición preparada")
        return directory, manifest
    source = ("https://object.pouta.csc.fi/OPUS-Books/v1/xml/" if corpus == "Books"
              else "https://object.pouta.csc.fi/OPUS-GlobalVoices/v2018q4/xml/")
    sources = download_books(base, source)
    old_directory = base / "aligned_v1"
    old_manifest = json.loads((old_directory / "manifest.json").read_text())
    exposed = set()
    for split in ("train", "validation"):
        old_path = old_directory / f"{split}.jsonl"
        if sha256(old_path) != old_manifest["splits"][split]["sha256"]:
            raise ValueError("Cambió el registro de exposición v1")
        for line in old_path.read_text().splitlines():
            exposed.add(json.loads(line)["group"])
    diagnostics = {}
    data_config = config["data"]
    records = (read_parallel_books(base, data_config["links_per_fragment"]) if corpus == "Books"
               else read_parallel_globalvoices(base, data_config, diagnostics))
    splits = split_iteration(records, exposed, data_config, corpus)
    manifest = {"corpus": corpus, "config": data_config, "sources": sources,
                "previous_exposed_groups": sorted(exposed), "preparation_diagnostics": diagnostics,
                "grouping": "autor (Books) o mes/artículo (GlobalVoices), unidos por copias normalizadas; componente retenido para cross-fit",
                "splits": {}}
    directory.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        selected = select_parallel(rows, data_config[f"{split}_max_bytes"], data_config["seed"])
        target = directory / f"{split}.jsonl"
        target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
        manifest["splits"][split] = {
            "sha256": sha256(target), "fragments": len(selected),
            "groups_before_subsampling": sorted({r["group"] for r in rows}),
            "groups": sorted({r["group"] for r in selected}),
            "original_groups": sorted({r["original_group"] for r in selected}),
            "works": sorted({r["work"] for r in selected}),
            "bytes": {lang: sum(len(r["texts"][lang].encode("utf-8")) for r in selected) for lang in ("en", "es")},
        }
    if set(manifest["splits"]["confirmation"]["original_groups"]) & exposed:
        raise AssertionError("La reserva contiene grupos expuestos")
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return directory, manifest


def read_split(directory: Path, manifest: dict, split: str, *, frozen_selection: Path | None = None):
    """La reserva requiere una selección congelada que identifique sus datos."""
    if split not in {"train", "signal_dev", "model_dev", "confirmation"}:
        raise ValueError("Partición desconocida")
    if split == "confirmation":
        if frozen_selection is None or not frozen_selection.exists():
            raise ValueError("No se puede abrir la reserva antes de congelar la selección")
        frozen = json.loads(frozen_selection.read_text())
        if frozen["data_hashes"][manifest["corpus"]] != {s: x["sha256"] for s, x in manifest["splits"].items()}:
            raise ValueError("La selección no corresponde a estas particiones")
    path = directory / f"{split}.jsonl"
    if sha256(path) != manifest["splits"][split]["sha256"]:
        raise ValueError("Cambió el contenido de la partición")
    return [json.loads(line) for line in path.read_text().splitlines()]
