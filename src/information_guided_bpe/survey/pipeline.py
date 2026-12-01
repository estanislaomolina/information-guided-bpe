"""Pipeline de resultados: ingesta -> tidy, registro de particiones, análisis, plan y entrenamiento.

Cada etapa lee la configuración (`configs/pipeline_v1.json`) y escribe en carpetas propias
bajo `outputs/`; ninguna modifica resultados de los experimentos 05-12. El runner
único es `scripts/run_pipeline.py`.

Etapas:
- `ingest`: lee los resultados existentes (estabilidad, tokenizadores del piloto, barrido de
  escala) y escribe el archivo tidy (`survey.tidy`).
- `ledger`: arma/actualiza el registro de particiones (`survey.ledger`).
- `analyze`: tablas T1-T5 desde el tidy, con IC (`survey.bootstrap`), tabla de diseño y la tabla
  de H2 (`t2_h2_loss_cv`: razón de CV de la pérdida por token pareada por semilla, `survey.h2`).
- `plan`: dimensiona el barrido de escala (`survey.scale`).
- `train`: ejecuta celdas del barrido (`survey.scale_run`).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from . import bootstrap, h2, ledger as ledger_module, scale, scale_run, tidy


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if row.get(c) is None else (f"{row[c]:.10g}" if isinstance(row[c], float) else row[c]) for c in columns])


# --------------------------------------------------------------------------- ingesta
def ingest_scale_runs(root: Path, output_root: str, *, experiment: str, corpus: str, language: str,
                      pretokenization: str = "whitespace", split: str = "model_dev",
                      policy: str = "equal_exposure") -> list[dict]:
    """Resultados de `survey.scale_run`: métricas por celda y por grupo (desde `doc_bits.npz`)."""
    if policy not in ('equal_exposure','bpe_checkpoint_v1'):
        raise ValueError('Política de ingesta desconocida')
    rows = []
    for path in sorted((Path(root) / output_root).glob("*/result.json")):
        result = _read(path)
        cell, train = result["cell"], result["train"]
        artifact_folder=path.parent
        if policy=='bpe_checkpoint_v1':
            comparison=train.get('compute_comparison')
            if comparison is None:raise ValueError('Falta recibo explícito de cómputo')
            if comparison['status']=='not_reached':continue  # El inventario informa este faltante, nunca cero.
            if comparison['status']!='reached':raise ValueError('Estado de cómputo desconocido')
            artifact_folder=path.parent/scale_run.COMPUTE_FOLDER
            receipt_path=artifact_folder/'comparison.json'
            if scale_run.file_sha256(receipt_path)!=comparison['receipt_sha256']:
                raise ValueError('Recibo de cómputo alterado')
            receipt=_read(receipt_path)
            if receipt['run_signature']!=result['signature']:raise ValueError('Corte de otra corrida')
            for name,digest in receipt['files'].items():
                if scale_run.file_sha256(artifact_folder/name)!=digest:raise ValueError('Artefacto de cómputo alterado')
            from . import token_losses
            records,_=token_losses.load_records(artifact_folder/'token_losses.npz')
            train={**train,**receipt['row'],'train_seconds':receipt['row']['seconds']}
            result={**result,'metrics':{'bpb':receipt['bpb'],'loss_cv':receipt['loss_cv'],
                'tokens':len(records['loss_bits']),'bytes':int(np.sum(records['byte_end']-records['byte_start']))}}
        # La política es parte del experimento tidy para impedir emparejamientos
        # entre final y corte manteniendo compatible el esquema histórico.
        panel_experiment=experiment if policy=='equal_exposure' else experiment+'__'+policy
        variant, tokenizer_seed = tidy.parse_variant(cell["rule"])
        identity = dict(source="synthetic" if result.get("synthetic") else "real", experiment=panel_experiment, corpus=corpus,
                        language=language, variant=variant, tokenizer_seed=tokenizer_seed,
                        vocab_size=cell["vocab_size"], pretokenization=pretokenization, model_size=cell["model"],
                        data_bytes=result["train_bytes_actual"], model_seed=cell["model_seed"],
                        cohort=cell["grid"], level="model")
        for metric in ("bpb", "bytes", "loss_cv", "tokens"):
            rows.append(tidy.make_row(**identity, split=split, group=tidy.ALL, metric=metric, value=result["metrics"][metric]))
        for metric, key in (("train_bytes", "train_bytes"), ("train_flops", "train_flops"), ("train_seconds", "train_seconds")):
            rows.append(tidy.make_row(**identity, split="train", group=tidy.ALL, metric=metric, value=train[key]))
        with np.load(path.parent / "doc_bits.npz", allow_pickle=False) as data:
            size, group = data["bytes"], data["group"]
            bits = data["bits"] if policy=='equal_exposure' else None
        if policy=='bpe_checkpoint_v1':
            with np.load(artifact_folder/'doc_bits.npz',allow_pickle=False) as data:bits=data['bits']
        if bits.shape!=size.shape or size.shape!=group.shape:
            raise ValueError('Grupos/bytes del corte incompatibles con desarrollo')
        if not math.isclose(float(bits.sum()/size.sum()),result['metrics']['bpb'],rel_tol=1e-9):
            raise ValueError('BPB de recibo y grupos incompatible')
        for name in sorted(set(group.tolist())):
            mask = group == name
            rows.append(tidy.make_row(**identity, split=split, group=name, metric="bpb", value=float(bits[mask].sum() / size[mask].sum())))
            rows.append(tidy.make_row(**identity, split=split, group=name, metric="bytes", value=float(size[mask].sum())))
    return rows


def ingest_token_loss_files(root: Path, pattern: str, source: str = "real") -> list[dict]:
    """Filas desde los .npz de `scripts/export_token_losses.py` (requieren los metadatos de identidad)."""
    from . import token_losses

    rows = []
    needed = ("experiment", "corpus", "language", "variant", "model_seed", "vocab_size", "pretokenization", "model_size", "split")
    for path in sorted(Path(root).glob(pattern)):
        records, meta = token_losses.load_records(path)
        missing = [k for k in needed if k not in meta]
        if missing:
            raise ValueError(f"{path.name}: faltan metadatos {missing}; exportar con las opciones de identidad")
        identity = {k: meta[k] for k in ("experiment", "corpus", "language", "variant", "model_seed", "vocab_size",
                                         "pretokenization", "model_size")}
        identity.update(source=source, tokenizer_seed=meta.get("tokenizer_seed"), data_bytes=None, cohort="token_losses")
        rows += tidy.rows_from_records(records, identity, split=meta["split"])
    return rows


def stage_ingest(root: Path, config: dict) -> dict:
    root, rows = Path(root), []
    for source in config["sources"]:
        kind = source["kind"]
        if kind == "stability":
            rows += tidy.ingest_stability(root / source.get("root", "."), root / source["config"],
                                          vocab_size=source.get("vocab_size", 512),
                                          pretokenization=source.get("pretokenization", "whitespace"),
                                          model_size=source.get("model_size", "xs"))
        elif kind == "pilot_tokenizers":
            path = root / source["summary"]
            if path.exists():
                rows += tidy.ingest_pilot_summary(path, experiment=source["experiment"], corpus=source["corpus"],
                                                  language=source["language"],
                                                  source="synthetic" if (root / "SYNTHETIC.json").exists() else "real")
        elif kind == "scale_runs":
            rows += ingest_scale_runs(root, source["output_root"], experiment=source["experiment"],
                                      corpus=source["corpus"], language=source["language"],
                                      pretokenization=source.get("pretokenization", "whitespace"),
                                      split=source.get("split", "model_dev"),policy=source.get("policy", "equal_exposure"))
        elif kind == "token_losses":
            rows += ingest_token_loss_files(root, source["glob"], "synthetic" if (root / "SYNTHETIC.json").exists() else "real")
        elif kind == "tidy":
            # Incorporar derivados ya validados (p. ej. categorías) sin volver
            # a leer pérdidas masivas ni cambiar la identidad del modelo.
            rows += tidy.read_tidy(root / source["path"])
        else:
            raise ValueError(f"Fuente desconocida: {kind}")
    digest = tidy.write_tidy(root / config["tidy"], rows)
    return {"rows": len(rows), "sha256": digest, "path": config["tidy"], "source": rows[0]["source"]}


# --------------------------------------------------------------------------- registro
def stage_ledger(root: Path, config: dict) -> dict:
    root = Path(root)
    path = root / config["ledger"]["path"]
    current = ledger_module.load(path) if path.exists() else ledger_module.empty()
    scanned = ledger_module.scan(root, current, tuple(config["ledger"].get("manifests", ("data/*/*/manifest.json",))))
    digest = ledger_module.save(path, scanned)
    return {"entries": len(scanned["entries"]), "sha256": digest, "table": ledger_module.table(scanned)}


# --------------------------------------------------------------------------- análisis
def spearman(x, y) -> float | None:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    ranks = lambda v: np.array([np.mean(np.flatnonzero(np.sort(v) == value)) + 1 for value in v])
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def _label(row) -> str:
    return row["variant"] if row["tokenizer_seed"] is None else f"{row['variant']}_s{row['tokenizer_seed']}"


def _conditions(rows):
    keys = ("experiment", "corpus", "language", "vocab_size", "model_size", "data_bytes", "pretokenization")
    return sorted({tuple(r[k] for k in keys) for r in rows if r["level"] == "model" and r["metric"] == "bpb"},
                  key=lambda t: tuple(str(x) for x in t)), keys


def analyze(rows: list[dict], config: dict, ledger: dict | None = None, out_dir: Path | None = None) -> dict:
    """Tablas T1-T5 y tabla de diseño. Devuelve las filas y escribe CSV si se pasa `out_dir`."""
    if rows:
        tidy.validate_rows(rows)
    settings = config["analysis"]
    baseline, split, boot = settings["baseline"], settings["split"], settings["bootstrap"]
    if split == "confirmation":
        if ledger is None or not any(e["status"] == "opened" and e["split"] in ("confirmation", "final_test") for e in ledger["entries"]):
            raise ValueError("No se puede analizar confirmation sin una apertura registrada en el registro de particiones")
    result = {"t1_tokenizers": [], "t2_variants": [], "t2_h2_loss_cv": [], "t3_categories": [], "t4_correlation": [],
              "t5_cost": [], "design": []}
    # T1 conserva exposición, experimento y split: signal_dev de selección no
    # puede sobreescribir una medición independiente de información.
    tokenizer_keys = ("source", "experiment", "corpus", "language", "variant", "tokenizer_seed",
                      "vocab_size", "pretokenization", "data_bytes", "split", "cohort")
    tokenizer_cells = {}
    for r in (x for x in rows if x["level"] == "tokenizer"):
        key = tuple(r[k] for k in tokenizer_keys)
        cell = tokenizer_cells.setdefault(key, {k: r[k] for k in tokenizer_keys})
        cell["variant"] = _label(r)
        cell["interpretation"] = ("selection_descriptive" if r["split"] in ("signal_dev", "dev")
                                  else "independent_split_requires_exposure_receipt")
        if r["metric"] in cell:
            raise ValueError("Métrica de tokenizador ambigua: filtrar condición")
        cell[r["metric"]] = r["value"]
    result["t1_tokenizers"] = list(tokenizer_cells.values())
    conditions, keys = _conditions(rows)
    for condition in conditions:
        where = dict(zip(keys, condition))
        subset = [r for r in rows if r["level"] == "model" and all(r[k] == v for k, v in where.items())]
        flows = {}
        for r in subset:
            if r["split"] == split and r["group"] == tidy.ALL and r["metric"] == "bpb":
                flows[(_label(r), r["model_seed"])] = r["value"]
        cvs = {(_label(r), r["model_seed"]): r["value"] for r in subset
               if r["split"] == split and r["group"] == tidy.ALL and r["metric"] == "loss_cv"}
        labels = sorted({k[0] for k in flows})
        if baseline not in labels:
            continue
        for label in labels:
            if label == baseline:
                continue
            seeds = sorted(s for (v, s) in flows if v == label and (baseline, s) in flows)
            if not seeds:
                continue
            ratios = [flows[(label, s)] / flows[(baseline, s)] for s in seeds]
            row = {**where, "variant": label, "baseline": baseline, "split": split, "seeds": len(seeds),
                   "bpb_variant": float(np.mean([flows[(label, s)] for s in seeds])),
                   "bpb_baseline": float(np.mean([flows[(baseline, s)] for s in seeds])),
                   "ratio_mean": float(np.mean(ratios)), "ratio_sd": float(np.std(ratios, ddof=1)) if len(ratios) > 1 else None,
                   "wins": int(sum(x < 1 for x in ratios))}
            if len(ratios) >= 2:
                t = bootstrap.seed_t_interval(ratios)
                row.update(t_lower=t["lower"], t_upper=t["upper"])
            try:
                parts = label.rsplit("_s", 1)
                matrices = bootstrap.matrices_from_tidy(
                    subset, variant=parts[0] if len(parts) == 2 and parts[1].isdigit() else label, baseline=baseline,
                    corpus=where["corpus"], language=where["language"], split=split, vocab_size=where["vocab_size"],
                    tokenizer_seed=int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else None)
                if len(matrices["groups"]) >= 2:
                    assessed = bootstrap.assess_ratio(matrices["variant"], matrices["baseline"], replicates=boot["replicates"],
                                                      confidence=boot["confidence"], seed=boot["seed"], unit="grupo",
                                                      min_clusters=boot["min_clusters"])
                    row.update(boot_lower=assessed["lower"], boot_upper=assessed["upper"],
                               cons_lower=assessed["conservative"]["lower"], cons_upper=assessed["conservative"]["upper"],
                               groups=len(matrices["groups"]), decision_interval=assessed["decision_interval"],
                               supported=assessed["decision_supported"], decision_context="agregación por grupos",
                               group_ratio=assessed["ratio"], group_t_lower=assessed["seed_t"]["lower"] if assessed["seed_t"] else None,
                               group_t_upper=assessed["seed_t"]["upper"] if assessed["seed_t"] else None,
                               warnings=" | ".join(assessed["warnings"]))
                    # En stability cada grupo se reevaluó con sus propias ventanas.
                    # Esas pérdidas no son una partición de las del flujo original;
                    # el IC conservador une bootstrap e IC t de ESA agregación.
                    group_bytes = matrices["bytes"].sum()
                    differs = any(
                        not math.isclose(float(bits[i].sum() / group_bytes), flows[(name, seed)], rel_tol=1e-9, abs_tol=1e-12)
                        for name, bits in ((label, matrices["variant"]), (baseline, matrices["baseline"]))
                        for i, seed in enumerate(matrices["seeds"]))
                    if differs:
                        row["warnings"] += (" | Las métricas por grupo no reproducen el flujo completo: "
                                            "los intervalos por grupos describen otra evaluación/contexto; "
                                            "no son el IC de ratio_mean ni de los BPB del flujo completo.")
                else:
                    row["warnings"] = ("Un único grupo (p. ej. un autor): no hay IC entre grupos; la decisión usa el IC t entre "
                                       "semillas, que no incluye variación entre fragmentos ni entre autores y no generaliza a otros grupos.")
            except ValueError as error:
                row["warnings"] = f"sin IC por grupos: {error}"
            if "supported" not in row and len(ratios) >= 2:
                row["supported"] = bool(row["t_upper"] < 1)
                row["decision_interval"] = "t entre semillas"
                row["decision_context"] = "flujo completo"
            expected = settings.get("required_seeds", {}).get(label)
            complete = expected is None or seeds == sorted(expected)
            row.update(paired_seed_ids=seeds, status="complete" if complete else "incomplete",
                       excluded_variant_seeds=sorted(s for v,s in flows if v==label and s not in seeds),
                       excluded_baseline_seeds=sorted(s for v,s in flows if v==baseline and s not in seeds))
            if not complete:
                row["supported"] = False
                row["warnings"] = row.get("warnings", "") + " | Faltan semillas predeclaradas; contraste incompleto"
            if len(seeds)==1:
                row["status"] = "descriptive_single_seed"
                row["supported"] = False
            result["t2_variants"].append(row)
            # H2 (secundaria): razón de CV de la pérdida por token, pareada por semilla. Solo si ambas
            # variantes tienen loss_cv; describe variación entre semillas, no entre documentos.
            h2_row = h2.seed_ratio_summary({s: v for (name, s), v in cvs.items() if name == label},
                                           {s: v for (name, s), v in cvs.items() if name == baseline})
            if h2_row is not None:
                paired_cv = sorted(s for name,s in cvs if name==label and (baseline,s) in cvs)
                h2_complete = expected is None or paired_cv==sorted(expected)
                result["t2_h2_loss_cv"].append({**where, "variant": label, "baseline": baseline, "split": split,
                    **h2_row, "paired_seed_ids": paired_cv,
                    "status": "incomplete" if not h2_complete else ("descriptive_single_seed" if len(paired_cv)==1 else "complete"),
                    "supported": bool(h2_complete and len(paired_cv)>1 and h2_row.get("supported",False)),
                    "uncertainty_scope": "paired seeds only; no group uncertainty without token-loss moments"})
            if row.get("ratio_sd") is not None:
                result["design"].append({**where, "variant": label, "seeds_observed": len(seeds), "seed_ratio_sd": row["ratio_sd"],
                                         **{f"mde_ratio_{s}_seeds": bootstrap.minimum_detectable_ratio(row["ratio_sd"], s) for s in (3, 6, 10, 20)}})
        # T3: categorías
        categories = sorted({r["metric"] for r in subset if r["metric"].startswith("bpb@") and r["split"] == split})
        for metric in categories:
            by = {}
            for r in subset:
                if r["metric"] == metric and r["split"] == split:
                    by.setdefault(_label(r), []).append((r["model_seed"], r["value"]))
            if baseline in by:
                base = dict(by[baseline])
                for label, values in by.items():
                    if label != baseline:
                        pairs = [v / base[s] for s, v in values if s in base]
                        if pairs:
                            result["t3_categories"].append({**where, "variant": label, "category": metric[4:],
                                                            "ratio_mean": float(np.mean(pairs)), "seeds": len(pairs)})
        # T5: costo
        for label in labels:
            cost = {"variant": label}
            for metric in ("train_flops", "train_seconds", "train_bytes"):
                values = [r["value"] for r in subset if r["metric"] == metric and _label(r) == label]
                cost[metric] = float(np.mean(values)) if values else None
            result["t5_cost"].append({**where, **cost})
    # T4 es una asociación dentro de un régimen fijo. Nunca juntar ×datos,
    # arquitecturas, experimentos o políticas como réplicas equivalentes.
    t4_keys = tuple(k for k in keys if k != "vocab_size")
    t4_conditions = {tuple(r[k] for k in t4_keys) for r in rows if r["level"]=="model" and r["metric"]=="bpb"}
    for condition in sorted(t4_conditions, key=lambda x:tuple(map(str,x))):
        where = dict(zip(t4_keys, condition))
        selected = [r for r in rows if r["level"]=="model" and all(r[k]==v for k,v in where.items())
                    and r["split"]==split and r["group"]==tidy.ALL]
        bpb = {}; model_cv = {}
        for r in selected:
            target = bpb if r["metric"]=="bpb" else model_cv if r["metric"]=="loss_cv" else None
            if target is not None:target.setdefault((_label(r),r['vocab_size']),{})[r["model_seed"]]=r["value"]
        candidates = [r for r in rows if r["level"]=="tokenizer" and r["corpus"]==where['corpus']
                      and r["language"]==where['language']
                      and r["pretokenization"]==where['pretokenization']]
        experiment = settings.get('tokenizer_experiment')
        if experiment is not None:candidates=[r for r in candidates if r['experiment']==experiment]
        # La exposición y split se deben elegir explícitamente si hay alternativas.
        identities={(r['experiment'],r['data_bytes'],r['split']) for r in candidates}
        tokenizer_metrics={}
        if len(identities)==1:
            for r in candidates:
                tokenizer_metrics.setdefault((_label(r),r['vocab_size']),{})[r['metric']]=r['value']
        for metric in ('information_cv','tokens_per_byte','loss_cv'):
            usable=[]
            for label,values in bpb.items():
                if metric=='loss_cv':
                    paired=sorted(set(values)&set(model_cv.get(label,{})))
                    if not paired:continue
                    x=float(np.mean([model_cv[label][seed] for seed in paired]))
                    y=float(np.mean([values[seed] for seed in paired]))
                else:
                    if metric not in tokenizer_metrics.get(label,{}):continue
                    x=tokenizer_metrics[label][metric];y=float(np.mean(list(values.values())))
                usable.append((x,y))
            result['t4_correlation'].append({**where,'split':split,'metric':metric,'n':len(usable),
                'spearman_with_bpb':spearman([x for x,y in usable],[y for x,y in usable]) if len(usable)>=4 else None,
                'status':'available_descriptive' if len(usable)>=4 else 'insufficient_points',
                'note':'Asociación descriptiva dentro del régimen; no mecanismo causal. Exposición de tokenizador ambigua' if len(identities)>1 else 'Asociación descriptiva dentro del régimen; no mecanismo causal'})
    if out_dir:
        for name, table in result.items():
            if table:
                columns = []
                for row in table:
                    columns += [c for c in row if c not in columns]
                write_csv(Path(out_dir) / f"{name}.csv", table, columns)
        (Path(out_dir) / "analysis.json").write_text(json.dumps(
            {"split": split, "baseline": baseline, "bootstrap": boot, "rows": {k: len(v) for k, v in result.items()}},
            indent=1), encoding="utf-8")
    return result


def stage_analyze(root: Path, config: dict) -> dict:
    root = Path(root)
    rows = tidy.read_tidy(root / config["tidy"])
    ledger = ledger_module.load(root / config["ledger"]["path"]) if (root / config["ledger"]["path"]).exists() else None
    result = analyze(rows, config, ledger, root / config["analysis"]["out_dir"])
    return {k: len(v) for k, v in result.items()} | {"out_dir": config["analysis"]["out_dir"]}


# --------------------------------------------------------------------------- escala
def stage_plan(root: Path, config: dict) -> dict:
    root = Path(root)
    plan_config = _read(root / config["scale"]["config"])
    tidy_path = root / config["tidy"]
    measured = scale.calibrate_flops_per_second(tidy.read_tidy(tidy_path)) if tidy_path.exists() else None
    if plan_config.get("flops_per_second") is None and measured:
        plan_config["flops_per_second_source"] = "mediana de las corridas del tidy (CPU de los pilotos; no representa una GPU)"
        plan_config["flops_per_second"] = measured
    cells = scale.plan(plan_config)
    out = root / config["scale"]["out_dir"]
    write_csv(out / "plan.csv", cells)
    requirements = scale.corpus_requirements(plan_config)
    write_csv(out / "corpus_requirements.csv", requirements)
    hours = [c["hours"] for c in cells if c["hours"] is not None]
    return {"cells": len(cells), "hours_total": sum(hours) if hours else None,
            "cells_without_enough_data": sum(not c["enough_data"] for c in cells),
            "out_dir": config["scale"]["out_dir"], "flops_per_second": plan_config.get("flops_per_second")}


def stage_train(root: Path, config: dict, *, backend: str, grid: str | None = None, limit: int | None = None) -> dict:
    root = Path(root)
    run_config = _read(root / config["scale"]["config"])
    cells = scale.expand_grids(run_config)
    if grid:
        cells = [c for c in cells if c["grid"] == grid]
    if limit is not None:
        cells = cells[:limit]
    if backend == "dry":
        run_config = {**run_config, "output_root": "outputs/_dryrun/" + Path(run_config["output_root"]).name}
    done = [scale_run.run_cell(cell, run_config, root, backend=backend) for cell in cells]
    return {"cells_run": len(done), "backend": backend, "output_root": run_config["output_root"]}
