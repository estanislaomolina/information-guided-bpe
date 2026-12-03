"""Materializa la base literal y la configuración de copia del preflight de 32K."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--bpe", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import RecentWordCopy, fingerprint, fit_depths, partition, tokenizers

    receipt = json.loads(args.receipt.read_bytes())
    baseline_sha = hashlib.sha256(args.bpe.read_bytes()).hexdigest()
    if baseline_sha != receipt["source_bpe_sha256"]:
        raise ValueError("El BPE no coincide con el del TP")
    baseline = tokenizers.load_tokenizer(args.bpe)
    if len(baseline.vocabulary) != 32768 or baseline.pretokenization != "gpt2":
        raise ValueError("Se esperaba el BPE GPT-2 de 32K")
    base = tokenizers.prefix(baseline, 32768 - receipt["slots"])
    rows = partition(args.train, 1024**2, "train")
    if fingerprint(rows) != receipt["fit"]:
        raise ValueError("La muestra de ajuste no coincide")
    texts = [text for _, _, text in rows]
    options = {key: receipt[key] for key in ("multi_only", "frequency_order")}
    depths = fit_depths(base, texts, receipt["slots"], **options)
    if [list(item) for item in depths] != receipt["depths"]:
        raise ValueError("La asignación de referencias no se reprodujo")
    tokenizer = RecentWordCopy.wrap(base, depths=depths, **options)
    for text in texts:
        if tokenizer.decode(tokenizer.encode(text)) != text:
            raise ValueError("Falló la reconstrucción")

    args.out.mkdir(parents=True, exist_ok=False)
    base_path = args.out / "recency_literal_32640.json"
    tokenizers.save_tokenizer(base_path, base)
    manifest = {
        "vocabulary_size": len(tokenizer.vocabulary),
        "baseline_sha256": baseline_sha,
        "literal_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "depths": depths,
        "fit": receipt["fit"],
        **options,
    }
    (args.out / "recency_32768.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
