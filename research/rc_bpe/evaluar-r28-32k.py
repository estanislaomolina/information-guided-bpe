"""Evalúa BPE del TP y recencia 32K sobre una cohorte externa congelada."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--bpe-vocab", type=Path, required=True)
    parser.add_argument("--bpe-results", type=Path, required=True)
    parser.add_argument("--recency-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "src"))
    from information_guided_bpe.survey import tokenizers
    from information_guided_bpe.survey.recent_word_copy import RecentWordCopy

    cohort = json.loads(args.cohort.with_suffix(".manifest.json").read_bytes())
    if sha(args.cohort) != cohort["sha256"]:
        raise ValueError("El corpus de evaluación no coincide con el recibo")
    docs = [json.loads(line) for line in args.cohort.read_bytes().splitlines()]
    texts = [doc["texts"]["en"] for doc in docs]
    groups = [doc["group"] for doc in docs]
    sizes = [len(text.encode()) for text in texts]
    if len(docs) != 256 or len(set(groups)) != 256 or sum(sizes) != cohort["bytes"]:
        raise ValueError("Tamaño o agrupación de la cohorte inesperados")

    vocab_dir = args.package / "tokenizer"
    spec = json.loads((vocab_dir / "recency_32768.json").read_bytes())
    literal = vocab_dir / "recency_literal_32640.json"
    if sha(args.bpe_vocab) != spec["baseline_sha256"] or sha(literal) != spec["literal_sha256"]:
        raise ValueError("Las huellas de vocabulario no coinciden")
    baseline = tokenizers.load_tokenizer(args.bpe_vocab)
    recency = RecentWordCopy.wrap(
        tokenizers.load_tokenizer(literal), depths=tuple(map(tuple, spec["depths"])),
        multi_only=spec["multi_only"], frequency_order=spec["frequency_order"],
    )
    arms = {"bpe": baseline, "recency": recency}
    streams = {}
    for arm, tokenizer in arms.items():
        def encode():
            for text in texts:
                ids = tokenizer.encode(text)
                if tokenizer.decode(ids) != text:
                    raise ValueError(f"Falló reconstrucción: {arm}")
                yield [32768, *ids]
        streams[arm] = np.fromiter(itertools.chain.from_iterable(encode()), dtype=np.int64)
    if args.preflight:
        for seed in (0, 1, 2):
            folder = args.bpe_results / f"main__v32768__xl__x1__bpe__s{seed}"
            receipt = json.loads((folder / "result.json").read_bytes())
            if (receipt["provenance"]["inputs"]["tokenizer"] != spec["baseline_sha256"]
                    or receipt["train"]["train_bytes"] != 7_773_977_386
                    or sha(folder / "model.pt") != receipt["train"]["checkpoint_sha256"]):
                raise ValueError(f"El control BPE s{seed} no coincide con el protocolo")
        print(json.dumps({"evaluation": cohort, "tokens": {
            arm: len(stream) - len(docs) for arm, stream in streams.items()
        }}, indent=2))
        return

    import torch
    from information_guided_bpe import lm
    from information_guided_bpe.survey import bootstrap, token_losses

    torch.set_num_threads(4)
    manifest = json.loads((args.recency_results / "manifest.json").read_bytes())
    if manifest["cohort_sha256"] != cohort["sha256"] or manifest["tokenizer"] != spec:
        raise ValueError("La tanda de recencia no corresponde al protocolo de evaluación")
    report = {"comparison": "equal_exposure", "evaluation": cohort, "models": {}}
    for arm, tokenizer in arms.items():
        lengths = lm.token_byte_lengths(tokenizer)
        results = []
        for seed in (0, 1, 2):
            if arm == "bpe":
                folder = args.bpe_results / f"main__v32768__xl__x1__bpe__s{seed}"
                receipt = json.loads((folder / "result.json").read_bytes())
                checkpoint = folder / "model.pt"
                expected = receipt["train"]["checkpoint_sha256"]
                if (receipt["provenance"]["inputs"]["tokenizer"] != spec["baseline_sha256"]
                        or receipt["cell"]["model_seed"] != seed):
                    raise ValueError("Recibo BPE incompatible")
                training = receipt["train"]
            else:
                receipt = json.loads((args.recency_results / f"recency-s{seed}.json").read_bytes())
                checkpoint = args.recency_results / f"recency-s{seed}.final.pt"
                expected = receipt["checkpoint_sha256"]
                training = receipt["final"]
            if sha(checkpoint) != expected or training["train_bytes"] != manifest["training_bytes"]:
                raise ValueError(f"Pesos o exposición incompatibles: {arm} s{seed}")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["config"] != manifest["model"]:
                raise ValueError(f"Arquitectura incompatible: {arm} s{seed}")
            model = lm.GPT(lm.GPTConfig(**saved["config"])).to("cuda")
            model.load_state_dict(saved["state_dict"])
            records = token_losses.evaluate_tokens(model, streams[arm], lengths, batch_size=8, device="cuda")
            token_losses.check_records(records, sizes)
            bits, _ = bootstrap.per_document_bits(records, len(docs))
            row = {"seed": seed, "bpb": float(bits.sum() / sum(sizes)),
                   "train_bytes": training["train_bytes"], "train_flops": training["train_flops"],
                   "checkpoint_sha256": expected, "bits_by_host": bits.tolist()}
            print(f"{arm} s{seed}: {row['bpb']:.6f} BPB", flush=True)
            results.append(row)
            del model, saved, records
        report["models"][arm] = results
    a, b = ([row["bits_by_host"] for row in report["models"][arm]]
            for arm in ("recency", "bpe"))
    report["recency/bpe"] = bootstrap.assess_ratio(a, b, unit="host", replicates=10000, seed=20261121)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Resultados: {args.out}")


if __name__ == "__main__":
    main()
