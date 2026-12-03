"""Preflight y entrenamiento de recencia 32K sobre el régimen del TP."""

import argparse
from array import array
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from information_guided_bpe.survey import tokenizers
from information_guided_bpe.survey.io import iter_documents
from information_guided_bpe.survey.recent_word_copy import RecentWordCopy

TRAIN_BYTES = 7_773_977_386
TRAIN_SHA = "73e90cfc2136fbf100571c36d920cadf6d0943c8b3936727f2e997589cc8de61"
DEV_SHA = "0647ec70ff3ce63008fb1ede7e578eefd8451149f8b05f9f2d6120cbc2fca168"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stream(path, tokenizer, limit=None, *, verify=False):
    used = 0
    for text in iter_documents(path, "en"):
        width = len(text.encode())
        if limit is not None and used + width > limit:
            break
        ids = tokenizer.encode(text)
        if verify and tokenizer.decode(ids) != text:
            raise ValueError("El texto no se reconstruye")
        yield [32768, *ids], width
        used += width


def write_train(path, target, tokenizer, identity):
    meta = target.with_suffix(".json")
    if meta.exists():
        prior = json.loads(meta.read_text())
        if prior["identity"] != identity or sha(target) != prior["stream_sha256"]:
            raise ValueError("El flujo guardado no coincide")
    else:
        partial = target.with_suffix(".part")
        total = 0
        with partial.open("wb") as f:
            for ids, width in stream(path, tokenizer, TRAIN_BYTES):
                block = array("H", ids)
                if sys.byteorder != "little":
                    block.byteswap()
                block.tofile(f)
                total += width
        if total != TRAIN_BYTES:
            raise ValueError(f"Exposición inesperada: {total}")
        os.replace(partial, target)
        staged = meta.with_suffix(".tmp")
        staged.write_text(json.dumps({"identity": identity, "stream_sha256": sha(target)}))
        os.replace(staged, meta)
    return np.memmap(target, dtype="<u2", mode="r")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "preflight", "train"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--cohort-sha")
    args = parser.parse_args()
    pack = Path(__file__).resolve().parent / "tokenizer"
    spec = json.loads((pack / "recency_32768.json").read_bytes())
    literal = pack / "recency_literal_32640.json"
    if sha(literal) != spec["literal_sha256"]:
        raise ValueError("El vocabulario base difiere")
    tokenizer = RecentWordCopy.wrap(
        tokenizers.load_tokenizer(literal), depths=tuple(map(tuple, spec["depths"])),
        multi_only=spec["multi_only"], frequency_order=spec["frequency_order"],
    )
    train_path = args.data / "train.jsonl"
    dev_path = args.data / "model_dev.jsonl"
    full = args.mode == "train"
    if full and (not args.cohort or not args.cohort_sha or sha(args.cohort) != args.cohort_sha):
        parser.error("Train requiere el archivo de cohorte auditada y su SHA-256")
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    if full:
        if sha(train_path) != TRAIN_SHA or sha(dev_path) != DEV_SHA:
            raise ValueError("El corpus no coincide con los recibos BPE del TP")
        ids = write_train(train_path, output / "train.u16", tokenizer, {
            "train_sha256": TRAIN_SHA, "tokenizer_spec_sha256": sha(pack / "recency_32768.json"),
        })
    else:
        ids = np.fromiter(itertools.chain.from_iterable(
            seq for seq, _ in stream(train_path, tokenizer, 2 * 1024**2, verify=True)
        ), dtype=np.uint16)
    dev = np.fromiter(itertools.chain.from_iterable(
        seq for seq, _ in stream(dev_path, tokenizer, None if full else 256 * 1024)
    ), dtype=np.uint16)
    print(f"Posiciones del flujo: {len(ids):,}; desarrollo: {len(dev):,}", flush=True)
    if args.mode == "check":
        return

    import torch
    from information_guided_bpe import lm
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise ValueError("CUDA no está disponible")
    lengths = lm.token_byte_lengths(tokenizer)
    budget = lm.stream_bytes(ids, lengths)
    if full and budget != TRAIN_BYTES:
        raise ValueError("El flujo no conserva los bytes")
    cfg = lm.GPTConfig(32769, layers=12, heads=12, width=768, context=512)
    identity = {"mode": args.mode, "model": cfg.__dict__, "tokenizer": spec,
                "training_bytes": budget, "cohort_sha256": args.cohort_sha}
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != identity:
        raise ValueError("La tanda guardada tiene otra configuración")
    manifest.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    for seed in (range(3) if full else (0,)):
        final = output / f"recency-s{seed}.final.pt"
        receipt = output / f"recency-s{seed}.json"
        if receipt.is_file():
            if sha(final) != json.loads(receipt.read_bytes())["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint final inválido: semilla {seed}")
            continue
        torch.cuda.reset_peak_memory_stats()
        model = lm.piece_initialized_gpt(cfg, tokenizer.vocabulary, seed).to("cuda")
        config = lm.TrainConfig(budget, batch_size=8, learning_rate=0.0003,
                                warmup_fraction=0.02, weight_decay=0.1, evaluations=2,
                                seed=seed, sampling="sequential_epochs")
        state = output / f"recency-s{seed}.state.pt"
        stop_step = 32 if state.exists() else 16
        print(f"Recencia 32K, semilla {seed}; reanudando: {state.exists()}", flush=True)
        started = time.perf_counter()
        try:
            history = lm.train(model, ids, dev, lengths, config, "cuda",
                               state_path=state, checkpoint_seconds=300,
                               should_stop=None if full else lambda step: step >= stop_step)
        except lm.TrainingInterrupted:
            if args.mode == "preflight":
                saved = torch.load(state, map_location="cpu", weights_only=True)
                step = saved["counters"]["step"]
                print(f"Preflight: paso {step}; {time.perf_counter()-started:.1f} s; "
                      f"pico reservado {torch.cuda.max_memory_reserved()/1024**3:.2f} GiB", flush=True)
                return
            raise
        if not full:
            raise ValueError("El preflight debe guardar y detenerse en el corte")
        staged = final.with_suffix(".tmp")
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, staged)
        os.replace(staged, final)
        payload = {"seed": seed, "final": history[-1], "checkpoint_sha256": sha(final)}
        staged = receipt.with_suffix(".tmp")
        staged.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(staged, receipt)
        print(f"Final: {final}", flush=True)


if __name__ == "__main__":
    main()
