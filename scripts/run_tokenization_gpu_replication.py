"""Réplica CUDA del piloto de cobertura con tres brazos y tres semillas."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter

from preflight_tokenization_gpu import save_reload
from run_tokenization_cpu_pilot import fingerprint, partition

from information_guided_bpe.survey import bootstrap, engine, token_losses, tokenizers
from information_guided_bpe.survey.greedy_cover import cover_with_resegmentation
from information_guided_bpe.survey.scale import MODEL_LADDER

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--excluded-groups", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    mib = 1024**2
    excluded = set(json.loads(args.excluded_groups.read_bytes()))
    if len(excluded) < 486:
        parser.error("Faltan grupos consumidos en el piloto CPU")
    train_tokenizer = partition(args.data / "train.jsonl", 8 * mib, "train")
    train_model = partition(args.data / "train.jsonl", 4 * mib, "train")
    train_groups = {row[1] for row in train_tokenizer + train_model}
    dev = partition(args.data / "model_dev.jsonl", mib, "development",
                    excluded_groups=excluded | train_groups)
    eval_groups_excluded = excluded | train_groups | {row[1] for row in dev}
    verify = partition(args.data / "model_dev.jsonl", 3 * mib, "verification",
                       excluded_groups=eval_groups_excluded)
    verification = fingerprint(verify)
    if verification["groups"] < 300:
        parser.error(f"Cohorte de verificación insuficiente: {verification['groups']} grupos")
    if verification["sha256"] != "8f62b9900fde00bc0744426c980f83de40df19759ca0657a502a0fb9cb1e64dc":
        parser.error("La cohorte no coincide con la fijada antes del entrenamiento")
    group_ids, inverse = np.unique([row[1] for row in verify], return_inverse=True)
    sizes = [len(row[2].encode("utf-8")) for row in verify]

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from information_guided_bpe import lm

    if not torch.cuda.is_available():
        parser.error("CUDA no está disponible")
    free, total = torch.cuda.mem_get_info()
    if total - free > 1024**3:
        parser.error("La GPU tiene más de 1 GiB ocupado")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    args.out.mkdir(parents=True, exist_ok=False)
    vocab = 2048
    seeds = (0, 1, 2)
    budget = 2 * fingerprint(train_model)["bytes"]
    config = lm.GPTConfig(vocab + 1, **MODEL_LADDER["xs"])
    manifest = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "tokenizer_train": fingerprint(train_tokenizer), "train": fingerprint(train_model),
                "development": fingerprint(dev), "verification": verification,
                "model": asdict(config), "seeds": seeds, "train_bytes_per_run": budget,
                "batch_size": 16, "learning_rate": 0.001, "excluded_group_count": len(excluded),
                "verification_groups": group_ids.tolist()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Cohorte fijada: {verification['groups']} grupos, {verification['bytes']} bytes", flush=True)

    rows = {}
    for arm in ("bpe", "coverage", "weighted"):
        print(f"{arm}: construyendo vocabulario", flush=True)
        started = perf_counter()
        texts = [row[2] for row in train_tokenizer]
        if arm == "bpe":
            tokenizer = engine.train_incremental(texts, vocab - 256, pretokenization="gpt2")
        else:
            groups = [row[1] for row in train_tokenizer] if arm == "weighted" else None
            tokenizer = cover_with_resegmentation(texts, vocab, pool=14336, groups=groups,
                                                   balance_candidates=arm == "weighted", balance_gain=False)
        build_seconds = perf_counter() - started
        reloaded = save_reload(args.out / f"{arm}.json", tokenizer)
        for _, _, text in dev:
            ids = reloaded.encode(text)
            if ids != tokenizer.encode(text) or b"".join(reloaded.vocabulary[i] for i in ids) != text.encode():
                raise ValueError(f"{arm}: cambió la segmentación al recargar")
        if len(reloaded.vocabulary) != vocab:
            raise ValueError(f"{arm}: vocabulario incompatible")
        streams = [tokenizers.encode_documents(reloaded, [row[2] for row in split])
                   for split in (train_model, dev, verify)]
        lengths = lm.token_byte_lengths(reloaded)
        rows[arm] = []

        def evaluate(model):
            records = token_losses.evaluate_tokens(model, streams[2], lengths, batch_size=16, device="cuda")
            token_losses.check_records(records, sizes)
            bits, _ = bootstrap.per_document_bits(records, len(verify))
            if not np.isfinite(bits).all():
                raise ValueError(f"{arm}: pérdidas inválidas")
            return np.bincount(inverse, weights=bits, minlength=len(group_ids)).tolist()

        for seed in seeds:
            print(f"{arm} semilla {seed}: entrenando", flush=True)
            cutoff = None if arm == "bpe" else rows["bpe"][seed]["final"]["train_flops"]
            training = lm.TrainConfig(budget, batch_size=16, learning_rate=0.001, evaluations=1,
                                      seed=seed, sampling="sequential_epochs", comparison_flops=cutoff)
            model = lm.piece_initialized_gpt(config, reloaded.vocabulary, seed).to("cuda")
            crossing_path = args.out / f"{arm}-s{seed}-cut.pt"

            def save_crossing(network, history_row):
                if history_row["train_flops"] <= 1.01 * cutoff:
                    torch.save(network.state_dict(), crossing_path)

            history = lm.train(model, streams[0], streams[1], lengths, training, device="cuda",
                               on_compute_comparison=save_crossing if cutoff else None)
            final = history[-1]
            if final["train_bytes"] != budget:
                raise ValueError(f"{arm}: exposición incompatible")
            torch.save({"config": asdict(config), "state_dict": model.state_dict()},
                       args.out / f"{arm}-s{seed}.pt")
            bits = evaluate(model)
            cut_bits = bits if arm == "bpe" else None
            if crossing_path.exists():
                model.load_state_dict(torch.load(crossing_path, map_location="cpu", weights_only=True))
                cut_bits = evaluate(model)
            row = {"seed": seed, "final": final, "tokenizer_seconds": build_seconds,
                   "verification_bpb": sum(bits) / verification["bytes"],
                   "bits_by_group": bits, "cut_bits_by_group": cut_bits,
                   "crossing": next((r for r in history if r["compute_comparison"]), None)}
            (args.out / f"{arm}-s{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            rows[arm].append(row)
            del model
            print(f"{arm} semilla {seed}: verificación BPB {row['verification_bpb']:.6f}", flush=True)

    comparisons = (("coverage", "bpe"), ("weighted", "bpe"), ("weighted", "coverage"))
    contrasts = {}
    for policy, key in (("equal_exposure", "bits_by_group"), ("equal_compute", "cut_bits_by_group")):
        contrasts[policy] = {}
        for arm, ref in comparisons:
            a, b = ([row[key] for row in rows[name]] for name in (arm, ref))
            contrasts[policy][f"{arm}/{ref}"] = (
                None if any(x is None for x in a + b)
                else bootstrap.assess_ratio(a, b, unit="grupo", replicates=10000, seed=20261121)
            )
    (args.out / "replication.json").write_text(json.dumps(contrasts, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Resultados: {args.out / 'replication.json'}", flush=True)


if __name__ == "__main__":
    main()
