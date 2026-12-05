"""Mide el efecto intrínseco de restringir referencias R28 a la ventana."""

import argparse
import json
from functools import cache
from pathlib import Path
import sys


def encode(tokenizer, parts, start, context, restrict):
    output = []
    previous = {}
    histories = {}
    count = 0
    for part, literal in parts:
        position = start + len(output)
        window_start = (position - 1) // context * context
        history = tokenizer._recent(histories, part, literal)
        ids = literal
        if history is not None:
            if len(literal) > 1 and part in history:
                if not restrict or previous[part] >= window_start:
                    ids = (tokenizer._reference_ids[len(part), history.index(part)],)
                    count += 1
            tokenizer._observe(histories, None, part, literal)
        previous[part] = position
        output.extend(ids)
    return output, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import RecentWordCopy, fingerprint, tokenizers
    from information_guided_bpe.survey.recent_word_copy import pretokenize

    report = json.loads(args.result.read_bytes())
    manifest = report["manifest"]
    groups = set(manifest["verification_groups"])
    context = manifest["model"]["context"]
    rows = []
    with args.dev.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row["texts"]["en"]
            if row["group"] in groups and 0 < len(text.encode()) <= 16384:
                rows.append((row["id"], row["group"], text))
    if fingerprint(rows) != manifest["evaluation"]:
        raise ValueError("Cohorte inesperada")
    arm = report["models"]["recency"][0]
    if arm["copy_frequency_order"]:
        raise ValueError("Se esperaba recencia")
    root = args.package / "receipts" / "r28-xs2048-verification"
    base = tokenizers.load_tokenizer(root / "combined.json")
    tokenizer = RecentWordCopy.wrap(base, depths=tuple(map(tuple, arm["copy_depths"])),
                                    multi_only=arm["copy_multi_only"])
    base_encode = cache(base.encode_part)
    totals = {"document": [0, 0], "window": [0, 0]}
    for _, _, text in rows:
        parts = [(part, base_encode(part)) for part in pretokenize(text, "gpt2")]
        for name, counts in totals.items():
            ids, count = encode(tokenizer, parts, counts[0] + 1, context, name == "window")
            if tokenizer.decode(ids) != text:
                raise ValueError(f"Falló reversibilidad: {name}")
            counts[0] += len(ids) + 1
            counts[1] += count
    print(json.dumps({
        "evaluation": manifest["evaluation"], "context": context,
        "arms": {name: {"tokens": n - len(rows), "references": refs}
                 for name, (n, refs) in totals.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
