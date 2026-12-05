import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import RecentWordCopy, fingerprint, tokenizers
    from information_guided_bpe.survey.recent_word_copy import pretokenize

    result = json.loads(args.result.read_bytes())
    manifest = result["manifest"]
    groups = set(manifest["verification_groups"])
    rows = []
    with (args.data / "model_dev.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            text = row["texts"]["en"]
            if row["group"] in groups and 0 < len(text.encode()) <= 16384:
                rows.append((row["id"], row["group"], text))
    if fingerprint(rows) != manifest["evaluation"]:
        raise ValueError("Evaluation fingerprint mismatch")

    context = manifest["model"]["context"]
    batch_size = manifest["batch_size"]
    docs = [text for _, _, text in rows]
    receipts = args.package / "receipts" / "r28-xs2048-verification"
    if args.checkpoint_dir:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from information_guided_bpe import lm

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(4)

    for arm, results in result["models"].items():
        vocab = receipts / ("combined.json" if arm == "recency" else "bpe.json")
        digest = hashlib.sha256(vocab.read_bytes()).hexdigest()
        if any(row["tokenizer_sha256"] != digest for row in results):
            raise ValueError("Tokenizer fingerprint mismatch")
        base = tokenizers.load_tokenizer(vocab)
        tokenizer = base
        if arm == "recency":
            row = results[0]
            tokenizer = RecentWordCopy.wrap(
                base, depths=tuple(map(tuple, row["copy_depths"])),
                multi_only=row["copy_multi_only"], frequency_order=row["copy_frequency_order"],
            )
        bos = len(tokenizer.vocabulary)
        stream = []
        references = outside = 0
        for text in docs:
            ids = tokenizer.encode(text)
            if tokenizer.decode(ids) != text:
                raise ValueError("Round trip failed")
            stream.append(bos)
            if arm == "recency":
                offset = 0
                previous = {}
                for part in pretokenize(text, "gpt2"):
                    position = len(stream) + offset
                    if ids[offset] >= len(base.vocabulary):
                        references += 1
                        window_start = (position - 1) // context * context
                        if previous[part] < window_start:
                            outside += 1
                        offset += 1
                    else:
                        offset += len(base.encode_part(part))
                    previous[part] = len(stream) + offset - 1
                if offset != len(ids):
                    raise ValueError("Reference accounting failed")
            stream.extend(ids)
        print(f"{arm}: {len(stream)-len(docs):,} tokens, "
              f"{references:,} references, {outside:,} outside evaluation window", flush=True)
        if args.checkpoint_dir:
            stream = np.asarray(stream, dtype=np.int64)
            lengths = lm.token_byte_lengths(tokenizer)
            for row in results:
                seed = row["seed"]
                path = args.checkpoint_dir / f"{arm}-s{seed}.final.pt"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                if saved["config"] != manifest["model"]:
                    raise ValueError("Model config mismatch")
                model = lm.GPT(lm.GPTConfig(**saved["config"])).to("cuda")
                model.load_state_dict(saved["state_dict"])
                score = lm.evaluate(model, stream, lengths, batch_size=batch_size, device="cuda")
                delta = score["bpb"] - row["evaluation_bpb"]
                print(f"{arm} s{seed}: BPB {score['bpb']:.9f}, "
                      f"bytes {score['bytes']:,}, delta {delta:+.9f}", flush=True)
                if score["bytes"] != manifest["evaluation"]["bytes"] or abs(delta) > 0.0001:
                    raise ValueError("Independent evaluation differs from receipt")


if __name__ == "__main__":
    main()
