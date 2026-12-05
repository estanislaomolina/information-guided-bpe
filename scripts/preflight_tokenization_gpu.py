"""Prueba acotada de los tres tokenizadores en desarrollo, con una semilla."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter

from run_tokenization_cpu_pilot import fingerprint, partition

from information_guided_bpe.survey import engine, tokenizers
from information_guided_bpe.survey.greedy_cover import cover_with_resegmentation
from information_guided_bpe.survey.minimum_path import MinimumPath
from information_guided_bpe.survey.scale import MODEL_LADDER


def save_reload(path, tokenizer):
    if isinstance(tokenizer, MinimumPath):
        payload = {"pieces": [piece.hex() for piece in tokenizer.vocabulary],
                   "scores": tokenizer.scores, "scheme": tokenizer.pretokenization}
        path.write_text(json.dumps(payload), encoding="utf-8")
        saved = json.loads(path.read_bytes())
        return MinimumPath(tuple(bytes.fromhex(piece) for piece in saved["pieces"]), (),
                           tuple(saved["scores"]), saved["scheme"])
    tokenizers.save_tokenizer(path, tokenizer)
    return tokenizers.load_tokenizer(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from information_guided_bpe import lm

    if not torch.cuda.is_available():
        parser.error("CUDA no está disponible")
    free, total = torch.cuda.mem_get_info()
    if total - free > 1024**3:
        parser.error("La GPU tiene más de 1 GiB ocupado: revisar nvidia-smi")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    tokenizer_rows = partition(args.data / "train.jsonl", 1024**2, "train")
    train_rows = partition(args.data / "train.jsonl", 512 * 1024, "train")
    dev_rows = partition(args.data / "model_dev.jsonl", 128 * 1024, "development",
                         excluded_groups={row[1] for row in tokenizer_rows})
    texts = [row[2] for row in tokenizer_rows]
    train = [row[2] for row in train_rows]
    dev = [row[2] for row in dev_rows]
    budget = fingerprint(train_rows)["bytes"]
    vocab = 2048
    configuration = lm.GPTConfig(vocab + 1, **MODEL_LADDER["xs"])
    settings = lm.TrainConfig(byte_budget=budget, batch_size=16, evaluations=1,
                              seed=0, sampling="sequential_epochs")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"scope": "development_smoke", "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(), "model": asdict(configuration),
              "training": asdict(settings), "tokenizer_train": fingerprint(tokenizer_rows),
              "train": fingerprint(train_rows), "development": fingerprint(dev_rows), "arms": {}}

    for arm in ("bpe", "coverage", "weighted"):
        print(f"{arm}: construyendo vocabulario", flush=True)
        started = perf_counter()
        if arm == "bpe":
            tokenizer = engine.train_incremental(texts, vocab - 256, pretokenization="gpt2")
        else:
            groups = [row[1] for row in tokenizer_rows] if arm == "weighted" else None
            tokenizer = cover_with_resegmentation(texts, vocab, pool=14336, groups=groups,
                                                   balance_candidates=arm == "weighted", balance_gain=False)
        construction_seconds = perf_counter() - started
        reloaded = save_reload(args.out / f"{arm}.json", tokenizer)
        if len(reloaded.vocabulary) != vocab or reloaded.vocabulary != tokenizer.vocabulary:
            raise ValueError(f"{arm}: vocabulario incompatible después de recargar")
        for text in dev:
            ids = reloaded.encode(text)
            original = b"".join(reloaded.vocabulary[token] for token in ids)
            if ids != tokenizer.encode(text) or original != text.encode("utf-8"):
                raise ValueError(f"{arm}: cambió la codificación o la reversibilidad")
        train_stream = tokenizers.encode_documents(reloaded, train)
        dev_stream = tokenizers.encode_documents(reloaded, dev)
        lengths = lm.token_byte_lengths(reloaded)
        torch.cuda.reset_peak_memory_stats()
        model = lm.piece_initialized_gpt(configuration, reloaded.vocabulary, settings.seed).to("cuda")
        print(f"{arm}: entrenando una época corta en CUDA", flush=True)
        history = lm.train(model, train_stream, dev_stream, lengths, settings, device="cuda")
        last = history[-1]
        if last["train_bytes"] != budget or last["val_bytes"] != report["development"]["bytes"]:
            raise ValueError(f"{arm}: exposición incompatible")
        report["arms"][arm] = {"construction_seconds": construction_seconds,
                               "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "final": last}
        del model
        print(f"{arm}: BPB de desarrollo {last['val_bpb']:.6f}", flush=True)
    (args.out / "preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
