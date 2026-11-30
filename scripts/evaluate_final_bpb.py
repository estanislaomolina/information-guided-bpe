"""Evaluar los checkpoints auditados sobre una reserva ya registrada como consumida."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import final_evaluation


def score(plan, documents, groups, protocol, *, device, batch_size):
    import numpy as np
    import torch

    from information_guided_bpe.lm import GPT, GPTConfig, token_byte_lengths
    from information_guided_bpe.survey import bootstrap, token_losses, tokenizers

    sizes = [len(text.encode("utf-8")) for text in documents]
    group_ids, inverse = np.unique(groups, return_inverse=True)
    matrices, rows = {}, []
    for entry in sorted(plan, key=lambda item: item["tokenizer"]):
        if not rows or entry["tokenizer"] != last_tokenizer:
            last_tokenizer = entry["tokenizer"]
            tokenizer = tokenizers.load_tokenizer(last_tokenizer)
            stream = tokenizers.encode_documents(tokenizer, documents)
            lengths = token_byte_lengths(tokenizer)
        saved = torch.load(entry["model"], map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**saved["config"]))
        model.load_state_dict(saved["state_dict"])
        del saved
        model.to(device)
        records = token_losses.evaluate_tokens(model, stream, lengths, batch_size, device)
        del model
        token_losses.check_records(records, sizes)
        bits, _ = bootstrap.per_document_bits(records, len(documents))
        if not np.isfinite(bits).all():
            raise ValueError(f"Pérdidas inválidas en {entry['cell']}")
        key = entry["policy"], entry["cell"]
        matrices[key] = np.bincount(inverse, weights=bits, minlength=len(group_ids))
        rows.append({"cell": key[1], "policy": key[0], "bpb": float(bits.sum() / sum(sizes)),
                     "tokens": len(records["loss_bits"]), "loss_cv": token_losses.loss_cv(records)})
        del records

    primary = protocol["primary"]
    contrasts = {}
    for policy in ("equal_exposure", protocol["compute"]["policy"]):
        paired = {}
        for rule in ("bpe", "information"):
            paired[rule] = np.stack([
                matrices[policy, f"main__v32768__xl__x1__{rule}__s{seed}"]
                for seed in (0, 1, 2)
            ])
        contrasts[policy] = bootstrap.assess_ratio(
            paired["information"], paired["bpe"], unit="grupo",
            confidence=primary["confidence"], replicates=primary["replicates"], seed=20261109,
        )
    return {"split": "final_test", "bytes": sum(sizes), "documents": len(documents),
            "groups": len(group_ids), "device": device, "batch_size": batch_size,
            "runs": rows, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--execute", action="store_true",
                        help="Medir una cohorte que ya tiene recibo de apertura")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    def read(path):
        return json.loads((ROOT / path).read_bytes())

    scale = read("configs/scale_main_v1.json")
    plan = final_evaluation.verified_checkpoints(
        args.artifacts, scale, read("docs/datos/main_development_v1_results.json")
    )
    print(f"{len(plan)} entradas de checkpoint verificadas.")
    if not args.execute:
        return
    output = ROOT / "outputs/final_evaluation_v1/bpb.json"
    if output.exists():
        raise FileExistsError("Ya existe un resultado final de BPB")
    import torch
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible")
    opening = read(final_evaluation.OPENING_PATH)
    documents, groups = final_evaluation.load_opened_documents(ROOT)
    result = score(plan, documents, groups, read("configs/evaluation_main_v1.json"),
                   device=args.device, batch_size=scale["batch_size"])
    result["test_sha256"] = opening["receipt"]["test_sha256"]
    result["opening_sha256"] = final_evaluation.sha256_json(opening)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(output)


if __name__ == "__main__":
    main()
