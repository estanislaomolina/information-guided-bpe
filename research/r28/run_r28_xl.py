"""Réplica CUDA de la ronda 28 sobre una cohorte nueva."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_tokenization_cpu_pilot import (
    ADAPTIVE_COPY_ROUND, AFFIX_ROUND, CONTEXT_COPY_ROUND, COPY_ROUND, FREQUENCY_COPY_ROUND, PAIR_COPY_ROUND,
    fingerprint, fit_copy_pair_arm, partition,
)
from preflight_tokenization_gpu import save_reload
from information_guided_bpe.survey import bootstrap, categories, engine, scale_categories, token_losses, tokenizers
from information_guided_bpe.survey.affix_boundaries import training_parts
from information_guided_bpe.survey.minimum_path import refine
from information_guided_bpe.survey.recent_word_copy import (
    COPY_SLOTS, DEPTH, MAX_WIDTH, MIN_WIDTH, RecentPairCopy, RecentWordCopy, fit_depths,
)
from information_guided_bpe.survey.scale import MODEL_LADDER

MIB = 1024**2
VOCAB = 2048
ARMS = ("bpe", "affix", "minimum_path", "combined")
GPU_DIGEST = "8f62b9900fde00bc0744426c980f83de40df19759ca0657a502a0fb9cb1e64dc"


def dump(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def make_tokenizer(arm, texts, affix_parts, *, adaptive_fit=None, frequency_round=False):
    if adaptive_fit is not None and arm != "bpe":
        base = engine.train_incremental(texts, VOCAB - 256 - 128, pretokenization="gpt2")
        multi_only = frequency_round or arm in ("admission", "combined")
        frequency = frequency_round and arm in ("frequency", "combined")
        depths = (fit_depths(base, adaptive_fit, 128, multi_only=multi_only, frequency_order=frequency)
                  if arm in ("adaptive", "combined") else tuple((width, 8) for width in range(3, 19)))
        return RecentWordCopy.wrap(base, depths=depths, multi_only=multi_only, frequency_order=frequency)
    if arm == "copy":
        return RecentWordCopy.wrap(engine.train_incremental(
            texts, VOCAB - 256 - COPY_SLOTS, pretokenization="gpt2"))
    use_path = arm in ("minimum_path", "combined")
    merges = VOCAB - 256
    seed_merges = (115 * merges + 99) // 100 if use_path else merges
    fit = affix_parts if arm in ("affix", "combined") else texts
    base = engine.train_incremental(fit, seed_merges, pretokenization="gpt2")
    return refine(base, texts, VOCAB) if use_path else base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gpu-excluded-groups", type=Path, required=True)
    parser.add_argument("--quick", type=Path, required=True)
    parser.add_argument("--stage", choices=("development", "verification"), required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--prior", type=Path, action="append", default=[])
    parser.add_argument("--baseline", type=Path, help="Recibo de desarrollo BPE compatible")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous-cuda", type=Path, required=True)
    parser.add_argument("--model-size", choices=("s", "preflight", "xl"), required=True)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.stage != "verification" or args.baseline is not None or len(args.prior) != 1:
        parser.error("La réplica requiere verification, un recibo CPU previo y cero modelos reutilizados")
    quick = json.loads(args.quick.read_text(encoding="utf-8"))
    round_name = quick["round"]
    if round_name != FREQUENCY_COPY_ROUND:
        parser.error("La réplica está acotada al método de la ronda 28")
    primary = "combined"
    if (round_name not in (AFFIX_ROUND, COPY_ROUND, ADAPTIVE_COPY_ROUND, FREQUENCY_COPY_ROUND,
                           PAIR_COPY_ROUND, CONTEXT_COPY_ROUND)
            or quick["stage"] != "development"
            or quick["prediction"]["contrasts"][primary]["ratio"] >= 1):
        parser.error("La candidata no mejoró frente a BPE en la prueba rápida")
    screened = None
    if args.stage == "verification":
        if args.development is None:
            parser.error("Se requiere el recibo de desarrollo de transferencia")
        screened = json.loads(args.development.read_text(encoding="utf-8"))
        if screened["manifest"]["stage"] != "development" or screened["manifest"]["round"] != round_name:
            parser.error("El recibo no corresponde a desarrollo de esta candidata")

    fit = partition(args.data / "train.jsonl", 8 * MIB, "train")
    train = partition(args.data / "train.jsonl", 4 * MIB, "train")
    adaptive_rows = (partition(args.data / "train.jsonl", MIB, "train")
                     if round_name in (ADAPTIVE_COPY_ROUND, FREQUENCY_COPY_ROUND,
                                       PAIR_COPY_ROUND, CONTEXT_COPY_ROUND) else None)
    train_groups = {row[1] for row in fit + train}
    excluded = set(json.loads(args.gpu_excluded_groups.read_bytes()))
    source = args.data / "model_dev.jsonl"
    gpu_dev = partition(source, MIB, "development", excluded_groups=excluded | train_groups)
    excluded.update(row[1] for row in gpu_dev)
    gpu_eval = partition(source, 3 * MIB, "verification", excluded_groups=excluded | train_groups)
    if fingerprint(gpu_eval)["sha256"] != GPU_DIGEST:
        parser.error("No coincide la cohorte de la réplica GPU previa")
    excluded.update(row[1] for row in gpu_eval)
    for prior_file in args.prior:
        previous = json.loads(prior_file.read_text(encoding="utf-8"))
        receipt = previous.get("manifest", previous)
        if receipt["stage"] != "verification":
            parser.error("El recibo previo debe corresponder a una verificación")
        excluded.update(receipt["verification_groups"])
    dev = partition(source, MIB, "development", excluded_groups=excluded | train_groups)
    dev_groups = {row[1] for row in dev}
    if screened is not None and any(screened["manifest"][name] != fingerprint(rows)
                                    for name, rows in (("tokenizer_train", fit), ("train", train),
                                                       ("development", dev))):
        parser.error("Cambió una muestra entre desarrollo y verificación")
    if screened is not None and adaptive_rows is not None:
        if screened["manifest"]["copy"]["allocation_train"] != fingerprint(adaptive_rows):
            parser.error("Cambió la muestra de ajuste de los rangos de copia")
    previous_path = args.previous_cuda
    previous_bytes = previous_path.read_bytes()
    previous_cuda = json.loads(previous_bytes)["manifest"]
    exclusions = excluded | train_groups | dev_groups
    original = partition(source, 3 * MIB, "verification", excluded_groups=exclusions)
    original_groups = {row[1] for row in original}
    original_fingerprint = fingerprint(original)
    if (previous_cuda["device"] != "cuda" or previous_cuda["round"] != round_name
            or previous_cuda["seeds"] != [0, 1, 2]
            or original_fingerprint["sha256"] != "9f1ba03f0de6b382f089ffb2b1076446bdfa53ad48dab99d037ca23902541fae"
            or previous_cuda["evaluation"] != original_fingerprint
            or set(previous_cuda["verification_groups"]) != original_groups):
        parser.error("El recibo no coincide con la replica CUDA de R28")
    exclusions.update(original_groups)
    verification = partition(source, 3 * MIB, "verification", excluded_groups=exclusions)
    groups, inverse = np.unique([row[1] for row in verification], return_inverse=True)
    if args.stage == "verification" and (len(groups) < 300 or set(groups) & exclusions):
        parser.error("Los grupos de verificación no cumplen el protocolo")
    sizes = [len(row[2].encode()) for row in verification]
    labels = [categories.label_bytes(row[2], {"numbers": categories.numbers}) for row in verification]
    number_bytes = sum(np.count_nonzero(label) for label in labels)

    cpu_reference = json.loads(args.prior[0].read_bytes())
    if (cpu_reference["manifest"]["round"] != round_name
            or cpu_reference["manifest"]["evaluation"]["sha256"]
            != "c19d2eb0cfecfa08810a6b353c27af30519dadc5a91a6e18070fba243b6371bc"):
        parser.error("El recibo previo no corresponde a la ronda 28 verificada en CPU")
    cohort = fingerprint(verification)
    previous_summary = {"sha256": hashlib.sha256(previous_bytes).hexdigest(),
                        "groups": len(original_groups), "evaluation": original_fingerprint}
    ablation_bytes = args.ablation.read_bytes()
    ablation = json.loads(ablation_bytes)
    prior_manifest = ablation["manifest"]
    if (prior_manifest["device"] != "cuda" or prior_manifest["round"] != round_name
            or prior_manifest["evaluation"] != cohort
            or prior_manifest["verification_groups"] != groups.tolist()
            or prior_manifest["train"] != fingerprint(train)
            or prior_manifest["previous_cuda"] != previous_summary):
        parser.error("El recibo de ablacion no coincide con las muestras de esta corrida")
    prior_flops = []
    for arm in ("bpe", "recency"):
        rows = ablation["models"][arm]
        if [row["seed"] for row in rows] != [0, 1, 2]:
            parser.error("Semillas inesperadas en la ablacion")
        prior_flops.extend(row["final"]["train_flops"] for row in rows)
    min_flops = min(prior_flops)
    exclusions.update(groups.tolist())
    previous_scale = partition(source, None, "verification", excluded_groups=exclusions)
    if fingerprint(previous_scale)["sha256"] != "da4701679a385da58744c16aac473c6b839959df4816d9f055a07e2ae5f2723c":
        parser.error("La cohorte de escala anterior no coincide")
    exclusions.update(row[1] for row in previous_scale)
    verification = partition(source, None, "development", excluded_groups=exclusions)
    groups, inverse = np.unique([row[1] for row in verification], return_inverse=True)
    if len(groups) < 300 or set(groups) & exclusions:
        parser.error("Los grupos nuevos no cumplen el protocolo")
    cohort = fingerprint(verification)
    if cohort["sha256"] != "58cffb701d9ab8ddecfdb4cb0be477742880eebcb075570b89c157d77130c2fe":
        parser.error("La cohorte de confirmacion no coincide")
    candidate_groups = set(groups.tolist())
    s_groups = {group for group in candidate_groups
                if hashlib.sha256(f"r28-scale-v1:{group}".encode()).digest()[0] % 2 == 0}
    s_rows = [row for row in verification if row[1] in s_groups]
    if args.model_size == "xl":
        if args.confirmation is None:
            parser.error("XL requiere el recibo de confirmacion s")
        confirmation = json.loads(args.confirmation.read_bytes())
        c = confirmation["equal_compute"]["recency/bpe"]
        cm = confirmation["manifest"]
        if (cm["evaluation"] != fingerprint(s_rows) or cm["model_size"] != "s"
                or cm["seeds"] != [0, 1, 2]
                or c["ratio"] > 0.98 or c["conservative"]["upper"] >= 1):
            parser.error("La confirmacion s no cumple el criterio acordado")
        verification = [row for row in verification if row[1] not in s_groups]
    else:
        verification = s_rows
    if args.model_size == "preflight":
        verification = dev[:64]
    groups, inverse = np.unique([row[1] for row in verification], return_inverse=True)
    cohort = fingerprint(verification)
    sizes = [len(row[2].encode()) for row in verification]
    labels = [categories.label_bytes(row[2], {"numbers": categories.numbers}) for row in verification]
    number_bytes = sum(np.count_nonzero(label) for label in labels)
    pilot_train = fingerprint(train)
    holdouts = (exclusions - train_groups) | candidate_groups
    train = partition(args.data / "train.jsonl", (4 if args.model_size == "preflight" else 128) * MIB, "train", excluded_groups=holdouts)
    if {row[1] for row in train} & holdouts:
        parser.error("Solapamiento entre el entrenamiento largo y las exclusiones")
    if args.plan_only:
        print(json.dumps({"evaluation": cohort, "train": fingerprint(train),
                          "excluded_groups": len(exclusions), "previous_cuda": previous_summary,
                          "min_ablation_flops": min_flops, "model_size": args.model_size}))
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA no está disponible")
    free, total = torch.cuda.mem_get_info()
    if total - free > 1024**3:
        parser.error("La GPU tiene más de 1 GiB ocupado")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from information_guided_bpe import lm

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    seeds = [0, 1, 2] if args.stage == "verification" else [0]
    arms = ARMS if args.stage == "verification" and round_name == AFFIX_ROUND else ("bpe", primary)
    if args.stage == "verification" and round_name == ADAPTIVE_COPY_ROUND:
        arms = ("bpe", "uniform", "adaptive", "admission", "combined")
    if args.stage == "verification" and round_name == FREQUENCY_COPY_ROUND:
        arms = ("bpe", "combined", "uniform", "adaptive", "frequency")
    if args.stage == "verification" and round_name == PAIR_COPY_ROUND:
        arms = ("bpe", "combined", "words", "pairs")
    if args.stage == "verification" and round_name == CONTEXT_COPY_ROUND:
        arms = ("bpe", "combined", "words")
    if args.model_size == "preflight":
        seeds = [0]
    arms = ("bpe", "recency")
    primary = "recency"
    large = args.model_size in ("preflight", "xl")
    layout = dict(MODEL_LADDER["xl" if large else "s"])
    if large:
        layout["layers"] = 14
    config = lm.GPTConfig(VOCAB + 1, **layout)
    batch_size = 4 if large else 16
    budget = 4 * fingerprint(train)["bytes"]
    with torch.random.fork_rng(devices=[]):
        flops_per_position = lm.GPT(config).train_flops_per_token()
        xs_config = lm.GPTConfig(VOCAB + 1, **MODEL_LADDER["xs"])
        xs_flops_per_position = lm.GPT(xs_config).train_flops_per_token()
    batch_flops = flops_per_position * batch_size * config.context
    xs_batch_positions = 16 * xs_config.context
    prior_positions = min_flops // (xs_flops_per_position * xs_batch_positions) * xs_batch_positions
    multiplier = 32 if large else 16
    target_flops = multiplier * prior_positions // (batch_size * config.context) * batch_flops
    if args.model_size == "preflight":
        target_flops = 128 * batch_flops
    from information_guided_bpe.survey.scale import parameter_counts
    print(f"Parametros: {parameter_counts(layout, VOCAB)['total']:,}", flush=True)
    if target_flops <= 0:
        parser.error("Presupuesto FLOPs invalido")
    print(f"Presupuesto comun: {target_flops} FLOPs estimados", flush=True)
    manifest = {"stage": args.stage, "round": round_name, "device": "cuda", "torch": torch.__version__,
                "tokenizer_source": "frozen_r28_cpu", "threads": 4, "tokenizer_train": fingerprint(fit), "train": fingerprint(train),
                "development": fingerprint(dev), "evaluation": fingerprint(verification),
                "verification_groups": groups.tolist(), "excluded_groups": len(exclusions),
                "previous_cuda": previous_summary, "model": asdict(config),
                "ablation_sha256": hashlib.sha256(ablation_bytes).hexdigest(),
                "target_flops": target_flops, "prior_positions": prior_positions,
                "model_size": args.model_size, "pilot_train": pilot_train,
                "learning_rate_schedule": "estimated_flops",
                "seeds": seeds, "arms": list(arms), "train_byte_cap": budget, "batch_size": batch_size,
                "learning_rate": 0.001, "primary": f"{primary}/bpe", "max_relative_compute_gap": 0.01}
    if round_name == COPY_ROUND:
        manifest["copy"] = {"min_width": MIN_WIDTH, "max_width": MAX_WIDTH, "depth": DEPTH}
    if adaptive_rows is not None:
        manifest["copy"] = {"slots": 128, "allocation_train": fingerprint(adaptive_rows),
                            "candidate_widths": [3, 24], "max_depth": 64,
                            "uniform_widths": [3, 18], "uniform_depth": 8}
        if round_name == FREQUENCY_COPY_ROUND:
            manifest["copy"]["primary_order"] = "frequency_then_recency"
        if round_name == PAIR_COPY_ROUND:
            manifest["copy"]["pair_slots"] = 64
            manifest["copy"]["pair_widths"] = [5, 32]
        if round_name == CONTEXT_COPY_ROUND:
            manifest["copy"]["primary_order"] = "previous_two_raw_bytes_then_frequency_then_recency"
    baseline = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        common = ("device", "torch", "threads", "tokenizer_train", "train", "development",
                  "evaluation", "verification_groups", "model", "seeds", "train_bytes_per_run",
                  "batch_size", "learning_rate")
        if args.stage != "development" or any(baseline["manifest"][key] != manifest[key] for key in common):
            parser.error("El recibo BPE previo no tiene el mismo régimen de desarrollo")
        manifest["baseline_sha256"] = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("El manifiesto existente no coincide con esta corrida")
    dump(manifest_path, manifest)
    results = {}
    for arm in arms:
        start = perf_counter()
        source_arm = "bpe" if arm == "bpe" else "combined"
        frozen = args.prior[0].parent / f"{source_arm}.json"
        payload = frozen.read_bytes()
        tokenizer_digest = hashlib.sha256(payload).hexdigest()
        reference = cpu_reference["models"][source_arm][0]
        if tokenizer_digest != reference["tokenizer_sha256"]:
            raise ValueError(f"{arm}: el vocabulario congelado no coincide con el piloto CPU")
        base = tokenizers.load_tokenizer(frozen)
        tokenizer = base
        if source_arm == "combined":
            if reference["copy_frequency_order"] is not True:
                raise ValueError("R28 debe ordenar la copia por frecuencia")
            tokenizer = RecentWordCopy.wrap(
                base, depths=tuple(map(tuple, reference["copy_depths"])),
                multi_only=reference["copy_multi_only"],
                frequency_order=arm == "combined",
            )
        tokenizer_path = args.out / f"{arm}.json"
        if tokenizer_path.exists() and tokenizer_path.read_bytes() != payload:
            raise ValueError(f"{arm}: el vocabulario cambió al retomar la corrida")
        staged = tokenizer_path.with_suffix(".tmp")
        staged.write_bytes(payload)
        staged.replace(tokenizer_path)
        tokenizer_seconds = perf_counter() - start
        if len(tokenizer.vocabulary) != VOCAB:
            raise ValueError(f"{arm}: vocabulario incompleto")
        for _, _, text in dev:
            if tokenizer.decode(tokenizer.encode(text)) != text:
                raise ValueError(f"{arm}: el vocabulario no reconstruye el texto")
        encode_start = perf_counter()
        if isinstance(tokenizer, (RecentWordCopy, RecentPairCopy)):
            streams = [np.fromiter((token for _, _, text in rows
                                    for token in [VOCAB, *tokenizer.encode(text)]), dtype=np.int64)
                       for rows in (train, dev, verification)]
        else:
            streams = [tokenizers.encode_documents(tokenizer, [r[2] for r in rows])
                       for rows in (train, dev, verification)]
        encoding_seconds = perf_counter() - encode_start
        lengths = lm.token_byte_lengths(tokenizer)
        results[arm] = []

        def score(model, *, diagnoses=False):
            records = token_losses.evaluate_tokens(model, streams[2], lengths, batch_size=batch_size, device="cuda")
            token_losses.check_records(records, sizes)
            bits, _ = bootstrap.per_document_bits(records, len(sizes))
            by_group = np.bincount(inverse, weights=bits, minlength=len(groups)).tolist()
            if not diagnoses:
                return by_group
            totals = scale_categories.aggregate_documents(records, labels).sum(axis=0)
            categories_bpb = {
                "numbers": {"bytes": int(number_bytes),
                            "bpb": float(totals[2] / number_bytes) if number_bytes else None},
                "other": {"bytes": int(sum(sizes) - number_bytes),
                          "bpb": float(totals[1] / (sum(sizes) - number_bytes))
                          if sum(sizes) > number_bytes else None},
            }
            return by_group, categories_bpb

        for index, seed in enumerate(seeds):
            output = args.out / f"{arm}-s{seed}.json"
            if arm == "bpe" and baseline is not None:
                saved = baseline["models"]["bpe"][index]
                previous_payload = (args.baseline.parent / "bpe.json").read_bytes()
                if (hashlib.sha256(previous_payload).hexdigest() != tokenizer_digest
                        or saved.get("tokenizer_sha256", tokenizer_digest) != tokenizer_digest
                        or saved["seed"] != seed or saved["final"]["train_bytes"] != budget):
                    raise ValueError("El artefacto BPE previo no tiene el mismo tokenizador o semilla")
                results[arm].append(saved)
                continue
            if output.exists():
                saved = json.loads(output.read_text(encoding="utf-8"))
                if saved["seed"] != seed or saved["final"]["train_bytes"] != budget:
                    raise ValueError(f"{arm}: recibo por semilla incompatible")
                if saved.get("tokenizer_sha256", tokenizer_digest) != tokenizer_digest:
                    raise ValueError(f"{arm}: huella de vocabulario incompatible")
                results[arm].append(saved)
                continue
            final_path = args.out / f"{arm}-s{seed}.final.pt"
            if output.exists() and final_path.exists():
                saved = json.loads(output.read_bytes())
                if saved["final"]["train_flops"] != target_flops or saved["seed"] != seed:
                    raise ValueError(f"{arm}: resultado previo incompatible")
                results[arm].append(saved)
                continue
            print(f"{arm}, semilla {seed}: entrenando en CUDA", flush=True)
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            model = lm.piece_initialized_gpt(config, tokenizer.vocabulary, seed).to("cuda")
            training = lm.TrainConfig(
                budget, batch_size=batch_size, learning_rate=0.001, evaluations=1,
                seed=seed, sampling="sequential_epochs", comparison_flops=target_flops,
                stop_at_comparison=True,
            )
            state_path = output.with_suffix(".state.pt")
            torch.cuda.synchronize()
            train_start = perf_counter()
            history = lm.train(model, streams[0], streams[1], lengths, training, device="cuda",
                               state_path=state_path, checkpoint_seconds=300)
            torch.cuda.synchronize()
            train_seconds = perf_counter() - train_start
            final = history[-1]
            if final["train_flops"] != target_flops:
                raise ValueError(f"{arm}: no alcanzó el presupuesto común exacto")
            final_path = args.out / f"{arm}-s{seed}.final.pt"
            temporary = final_path.with_suffix(".tmp")
            torch.save({"config": asdict(config), "state_dict": model.state_dict()}, temporary)
            temporary.replace(final_path)
            bits, categories_bpb = score(model, diagnoses=True)
            row = {"seed": seed, "final": final, "evaluation_bpb": sum(bits) / sum(sizes),
                   "bits_by_group": bits, "train_seconds": train_seconds,
                   "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                   "tokenizer_seconds": tokenizer_seconds, "encoding_seconds": encoding_seconds,
                   "tokenizer_sha256": tokenizer_digest, "categories": categories_bpb,
                   **({"pair_depths": tokenizer.depths, "word_depths": tokenizer.words.depths}
                      if isinstance(tokenizer, RecentPairCopy) else {}),
                   **({"copy_depths": tokenizer.depths, "copy_multi_only": tokenizer.multi_only,
                       "copy_frequency_order": tokenizer.frequency_order}
                      if isinstance(tokenizer, RecentWordCopy) else {}),
                   **({"copy_context_bytes": tokenizer.context_bytes} if round_name == CONTEXT_COPY_ROUND
                      and isinstance(tokenizer, RecentWordCopy) else {}),
                   "seconds": perf_counter() - start}
            dump(output, row)
            results[arm].append(row)
    report = {"manifest": manifest, "models": results}
    if len(results) != len(arms):
        report["stopped_before_ablations"] = True
    pairs = [(arm, "bpe") for arm in results if arm != "bpe"]
    if primary in results:
        pairs.extend((primary, arm) for arm in results if arm not in ("bpe", primary))
    for policy, key in (("equal_compute", "bits_by_group"),):
        report[policy] = {}
        for arm, ref in pairs:
            a, b = ([row[key] for row in results[method]] for method in (arm, ref))
            contrast = None
            if not any(row is None for row in a + b):
                contrast = (bootstrap.assess_ratio(a, b, unit="grupo", replicates=10000, seed=20261121)
                            if len(seeds) == 3 else {"ratio": float(np.sum(a) / np.sum(b))})
            report[policy][f"{arm}/{ref}"] = contrast
    primary_result = report["equal_compute"][manifest["primary"]]
    upper = primary_result.get("conservative", {}).get("upper")
    meets_point = primary_result["ratio"] <= 0.98
    report["decision"] = {
        "relative_reduction_pct": 100 * (1 - primary_result["ratio"]),
        "point_at_least_two_pct": meets_point,
        "conservative_supports_improvement": upper is not None and upper < 1,
        "conservative_supports_two_pct": upper is not None and upper <= 0.98,
        "passes_gpu_replication": args.stage == "verification" and meets_point and upper is not None and upper < 1,
    }
    dump(args.out / "result.json", report)
    print(f"Resultados: {args.out / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
