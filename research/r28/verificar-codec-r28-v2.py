"""Prueba de codificación aritmética para BPE y R28."""

import argparse
from bisect import bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

HALF = 1 << 31
QUARTER = HALF >> 1
TOTAL = 1 << 20
HEADER = struct.Struct(">II")


class Range:
    def __init__(self, payload=None):
        self.low, self.high = 0, (1 << 32) - 1
        self.pending = 0
        self.bits = []
        self.payload = payload
        self.pos = 0
        self.value = 0
        if payload is not None:
            for _ in range(32):
                self.value = 2 * self.value + self.read_bit()

    def read_bit(self):
        byte, offset = divmod(self.pos, 8)
        self.pos += 1
        return (self.payload[byte] >> (7 - offset)) & 1 if byte < len(self.payload) else 0

    def emit(self, bit):
        self.bits.append(bit)
        self.bits.extend([1 - bit] * self.pending)
        self.pending = 0

    def symbol(self, cdf, symbol=None):
        width = self.high - self.low + 1
        total = cdf[-1]
        if self.payload is not None:
            scaled = ((self.value - self.low + 1) * total - 1) // width
            symbol = bisect_right(cdf, scaled) - 1
        self.high = self.low + width * cdf[symbol + 1] // total - 1
        self.low += width * cdf[symbol] // total
        while True:
            if self.high < HALF:
                shift, bit = 0, 0
            elif self.low >= HALF:
                shift, bit = HALF, 1
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                shift, bit = QUARTER, None
            else:
                break
            if self.payload is not None:
                self.value = (self.value - shift) * 2 + self.read_bit()
            elif bit is None:
                self.pending += 1
            else:
                self.emit(bit)
            self.low = (self.low - shift) * 2
            self.high = (self.high - shift) * 2 + 1
        return symbol

    def finish(self):
        self.pending += 1
        self.emit(int(self.low >= QUARTER))
        self.bits.extend([0] * (-len(self.bits) % 8))
        return bytes(sum(self.bits[i+j] << (7-j) for j in range(8))
                     for i in range(0, len(self.bits), 8))


def roundtrip(ids, distribution):
    encoder = Range()
    prefix = []
    ideal = quantized = 0.0
    for token in ids:
        cdf, log_probs = distribution(prefix)
        encoder.symbol(cdf, token)
        ideal -= float(log_probs[token]) / math.log(2)
        quantized -= math.log2((cdf[token + 1] - cdf[token]) / cdf[-1])
        prefix.append(token)
    payload = encoder.finish()
    frame = HEADER.pack(len(ids), len(payload)) + payload
    count, size = HEADER.unpack_from(frame)
    if size != len(frame) - HEADER.size:
        raise ValueError("Tamaño de flujo inesperado")
    decoder = Range(frame[HEADER.size:])
    prefix = []
    for _ in range(count):
        cdf, _ = distribution(prefix)
        prefix.append(decoder.symbol(cdf))
    if prefix != list(ids):
        raise ValueError("El flujo no recuperó los IDs")
    return prefix, ideal, quantized, 8 * len(payload), 8 * len(frame)


def self_test():
    import random
    rng = random.Random(28)
    for length in (1, 2, 31, 128, 4096):
        ids = [rng.randrange(3) for _ in range(length)]
        def distribution(prefix):
            freq = (1, 6, 2) if len(prefix) % 2 else (3, 1, 5)
            return (0, freq[0], freq[0] + freq[1], 9), [math.log(f/9) for f in freq]
        _, _, ideal, payload, frame = roundtrip(ids, distribution)
        if not ideal <= payload + 1 or frame != payload + 64:
            raise ValueError("Contabilidad incorrecta")
    print("Prueba sintética del códec OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--documents", type=int, default=16)
    args = parser.parse_args()
    self_test()
    if not any((args.package, args.data, args.run)):
        return
    if not all((args.package, args.data, args.run)):
        parser.error("Indicar --package, --data y --run juntos")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import fingerprint, RecentWordCopy, tokenizers
    from information_guided_bpe import lm
    import numpy as np
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = json.loads((args.run / "result.json").read_bytes())
    groups = set(result["manifest"]["verification_groups"])
    rows = []
    with (args.data / "model_dev.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            text = row["texts"]["en"]
            if row["group"] in groups and 0 < len(text.encode()) <= 16384:
                rows.append((row["id"], row["group"], text))
    if fingerprint(rows) != result["manifest"]["evaluation"]:
        raise ValueError("La cohorte no coincide con el recibo XL")
    candidates = [row for row in rows if 256 <= len(row[2].encode()) <= 450]
    if args.documents < 1:
        parser.error("--documents debe ser positivo")
    ordered = sorted(candidates, key=lambda row: hashlib.sha256(
        f"r28-codec-v1:{row[0]}".encode()).digest())
    sample = []
    sampled_groups = set()
    for row in ordered:
        if row[1] in sampled_groups:
            continue
        sample.append(row)
        sampled_groups.add(row[1])
        if len(sample) == args.documents:
            break
    if len(sample) != args.documents:
        raise ValueError("La cohorte no tiene suficientes grupos candidatos")
    width = sum(len(row[2].encode()) for row in sample)
    vocabs = args.package / "receipts" / "r28-xs2048-verification"
    report = {"sample": fingerprint(sample), "frame_header_bits_per_document": 64, "arms": {}}
    for arm in ("bpe", "recency"):
        name = "bpe.json" if arm == "bpe" else "combined.json"
        vocab = vocabs / name
        tokenizer = tokenizers.load_tokenizer(vocab)
        reference = result["models"][arm][0]
        if hashlib.sha256(vocab.read_bytes()).hexdigest() != reference["tokenizer_sha256"]:
            raise ValueError("Vocabulario inesperado")
        if arm == "recency":
            tokenizer = RecentWordCopy.wrap(
                tokenizer, depths=tuple(map(tuple, reference["copy_depths"])),
                multi_only=reference["copy_multi_only"],
                frequency_order=reference["copy_frequency_order"],
            )
        encoded = [(text, tokenizer.encode(text)) for _, _, text in sample]
        bos = len(tokenizer.vocabulary)
        report["arms"][arm] = []
        for reference in result["models"][arm]:
            seed = reference["seed"]
            saved = torch.load(args.run / f"{arm}-s{seed}.final.pt", map_location="cpu", weights_only=True)
            if saved["config"] != result["manifest"]["model"]:
                raise ValueError("Configuracion inesperada")
            if any(len(ids) > saved["config"]["context"] for _, ids in encoded):
                raise ValueError("Un documento no cabe en el contexto")
            model = lm.GPT(lm.GPTConfig(**saved["config"])).to("cuda").eval()
            model.load_state_dict(saved["state_dict"])
            del saved

            @torch.inference_mode()
            def distribution(prefix):
                x = torch.tensor([[bos, *prefix]], dtype=torch.long, device="cuda")
                log_probs = model(x)[0, -1].double().cpu().log_softmax(dim=-1).numpy()
                frequencies = 1 + np.floor(np.exp(log_probs) * (TOTAL - len(log_probs))).astype(np.int64)
                frequencies[np.argmax(log_probs)] += TOTAL - int(frequencies.sum())
                return [0, *np.cumsum(frequencies).tolist()], log_probs

            rows = []
            started = perf_counter()
            for text, ids in encoded:
                recovered, ideal, quantized, payload, framed = roundtrip(ids, distribution)
                if tokenizer.decode(recovered).encode() != text.encode():
                    raise ValueError(f"Los bytes decodificados difieren en {arm} s{seed}")
                rows.append((ideal, quantized, payload, framed))
            ideal, quantized, payload, framed = map(sum, zip(*rows))
            metrics = {"seed": seed, "tokens": sum(len(ids) for _, ids in encoded),
                       "canonical_bpb": ideal / width, "quantized_bits": quantized,
                       "payload_bits": payload, "framed_bits": framed,
                       "framed_bpb": framed / width, "roundtrip_seconds": perf_counter() - started}
            report["arms"][arm].append(metrics)
            print(arm, json.dumps(metrics), flush=True)
            del model
    for metric in ("payload_bits", "framed_bits", "canonical_bpb"):
        bpe, recency = (sum(row[metric] for row in report["arms"][arm])
                        for arm in ("bpe", "recency"))
        report[f"{metric}_reduction_pct"] = 100 * (1 - recency / bpe)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
