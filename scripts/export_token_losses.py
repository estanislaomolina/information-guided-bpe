"""Exportar la pérdida por token (con su rango de bytes) de un modelo ya entrenado.

Lee un checkpoint y un tokenizador existentes y un split de DESARROLLO (la
reserva sigue protegida por `read_split`), recorre el flujo con la política de
`lm.evaluate` y guarda un .npz con una fila por token: token_id, doc,
byte_start, byte_end, loss_bits, window_position (ver `survey.token_losses`).
Con la verificación activa (por defecto) exige que el BPB por token coincida
con `lm.evaluate`. No reentrena ni modifica ningún resultado.

Ejemplo:
  python scripts/export_token_losses.py \
      --model outputs/stability_v1/Books/en/models/bpe_seed0/model.pt \
      --tokenizer outputs/stability_v1/Books/en/tokenizers/bpe.json \
      --data-dir data/opus_books/iteration_v2 --split model_dev --language en \
      --out outputs/token_losses/Books_en_bpe_seed0_model_dev.npz
Los tokenizadores del formato `survey` (esquema gpt2) se detectan solos.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", default="model_dev", choices=["model_dev", "signal_dev"])
    parser.add_argument("--language", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2, help="Hilos CPU de PyTorch para reproducir la evaluación")
    parser.add_argument("--no-verify", action="store_true", help="Omitir la comparación con lm.evaluate")
    for name in ("experiment", "corpus", "variant", "pretokenization", "model-size"):
        parser.add_argument(f"--{name}", help="Identidad para el archivo tidy (opcional)")
    for name in ("model-seed", "vocab-size", "tokenizer-seed"):
        parser.add_argument(f"--{name}", type=int, help="Identidad para el archivo tidy (opcional)")
    args = parser.parse_args()

    import torch

    if args.threads < 1:
        parser.error("--threads debe ser positivo")
    torch.set_num_threads(args.threads)

    from information_guided_bpe.iteration import load_tokenizer as load_reference_tokenizer
    from information_guided_bpe.iteration_data import read_split
    from information_guided_bpe.lm import GPT, GPTConfig, token_byte_lengths
    from information_guided_bpe.survey import token_losses
    from information_guided_bpe.survey.tokenizers import FORMAT, encode_documents, load_tokenizer

    saved = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    tokenizer = load_tokenizer(args.tokenizer) if saved.get("format") == FORMAT else load_reference_tokenizer(args.tokenizer)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**checkpoint["config"])).to(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    documents = [r["texts"][args.language] for r in read_split(args.data_dir, manifest, args.split)]
    lengths = token_byte_lengths(tokenizer)
    stream = encode_documents(tokenizer, documents)
    records = token_losses.evaluate_tokens(model, stream, lengths, args.batch_size, args.device, verify=not args.no_verify)
    token_losses.check_records(records, [len(d.encode("utf-8")) for d in documents])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    identity = {k: v for k, v in {
        "experiment": args.experiment, "corpus": args.corpus, "variant": args.variant, "model_seed": args.model_seed,
        "vocab_size": args.vocab_size, "tokenizer_seed": args.tokenizer_seed, "pretokenization": args.pretokenization,
        "model_size": args.model_size}.items() if v is not None}
    token_losses.save_records(args.out, records, model=str(args.model), tokenizer=str(args.tokenizer),
                              split=args.split, language=args.language, bpb=token_losses.bits_per_byte(records),
                              checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                              tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                              split_sha256=manifest["splits"][args.split]["sha256"],
                              python_version=sys.version.split()[0], torch_version=str(torch.__version__),
                              device=args.device, threads=args.threads, batch_size=args.batch_size,
                              verified=not args.no_verify, **identity)
    print(f"{len(records['loss_bits'])} tokens, BPB {token_losses.bits_per_byte(records):.6f} -> {args.out}")


if __name__ == "__main__":
    main()
