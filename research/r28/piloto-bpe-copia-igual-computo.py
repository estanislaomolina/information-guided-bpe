"""Piloto de copia con fragmentos comunes e historial reiniciado."""

import argparse
from collections import defaultdict
from functools import cache
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import RecentWordCopy, fingerprint, partition, tokenizers
    from information_guided_bpe import lm
    from information_guided_bpe.survey import bootstrap
    from information_guided_bpe.survey.recent_word_copy import pretokenize
    import torch
    from torch.nn import functional as F

    context = 128
    batch_size = 8
    epochs = 2
    device = "cpu" if args.smoke else "cuda"
    train = partition(args.data / "train.jsonl", (2 if args.smoke else 256) * 1024, "train")
    fit = partition(args.data / "train.jsonl", 8 * 1024**2, "train")
    prior_train = partition(args.data / "train.jsonl", 64 * 1024, "train")
    prior_eval = partition(
        args.data / "model_dev.jsonl", 64 * 1024, "development",
        excluded_groups={row[1] for row in fit + prior_train},
    )
    eval_rows = partition(
        args.data / "model_dev.jsonl", (2 if args.smoke else 256) * 1024, "development",
        excluded_groups={row[1] for row in fit + train + prior_eval},
    )
    groups = sorted({row[1] for row in eval_rows})
    group_index = {group: index for index, group in enumerate(groups)}
    sources = args.package / "receipts/r28-xs2048-verification"
    baseline = tokenizers.load_tokenizer(sources / "bpe.json")
    base_copy = tokenizers.load_tokenizer(sources / "combined.json")
    receipt = json.loads((sources / "result.json").read_bytes())["models"]["combined"][0]
    depths = tuple(map(tuple, receipt["copy_depths"]))
    recency = RecentWordCopy.wrap(base_copy, depths=depths, multi_only=True)
    bos = len(baseline.vocabulary)
    policy = dict(depths)
    slots = recency.references
    action = {slot: index for index, slot in enumerate(slots)}
    literal = cache(baseline.encode_part)
    backing = cache(base_copy.encode_part)

    class CopyGPT(lm.GPT):
        def __init__(self, config):
            super().__init__(config)
            self.copy_head = torch.nn.Linear(config.width, len(slots), bias=False)

        def forward(self, ids):
            positions = torch.arange(ids.shape[1], device=ids.device)
            hidden = self.token_embedding(ids) + self.position_embedding(positions)
            for block in self.blocks:
                hidden = block(hidden)
            hidden = self.norm(hidden)
            return torch.cat((self.head(hidden), self.copy_head(hidden)), dim=-1)

    def candidate_rows(prefix, targets):
        raw = bytearray(b"".join(baseline.vocabulary[token] for token in prefix if token != bos))
        options = []
        for token in targets:
            # The final pretoken can still change as more bytes arrive.
            parts = list(pretokenize(raw.decode("utf-8", errors="ignore"), "gpt2"))
            histories = defaultdict(list)
            for part in parts[:-1]:
                width = len(part)
                if width in policy and part.removeprefix(b" ").decode().isalpha() and len(backing(part)) > 1:
                    history = histories[width]
                    if part in history:
                        history.remove(part)
                    history.insert(0, part)
                    del history[policy[width]:]
            options.append(tuple((action[width, rank], literal(part))
                                 for width, history in histories.items()
                                 for rank, part in enumerate(history)))
            raw.extend(baseline.vocabulary[token])
        return options

    def segments(text):
        pieces = []
        length = 0
        chunks = []
        for part in pretokenize(text, "gpt2"):
            positions = max(len(literal(part)), len(backing(part)))
            if positions > context:
                if pieces:
                    chunks.append(b"".join(pieces))
                    pieces = []
                    length = 0
                # Un pretoken largo se divide sin cortar caracteres UTF-8.
                part_chunks = []
                for char in part.decode("utf-8"):
                    part_chunks.append(char.encode())
                    if sum(map(len, part_chunks)) >= context - 4:
                        chunks.append(b"".join(part_chunks))
                        part_chunks = []
                if part_chunks:
                    chunks.append(b"".join(part_chunks))
                continue
            if pieces and length + positions > context:
                chunks.append(b"".join(pieces))
                pieces = []
                length = 0
            pieces.append(part)
            length += positions
        if pieces:
            chunks.append(b"".join(pieces))
        if b"".join(chunks) != text.encode():
            raise ValueError("La división no conserva el texto")
        def verify(chunk):
            fragment = chunk.decode("utf-8")
            if max(len(baseline.encode(fragment)), len(recency.encode(fragment))) <= context:
                return [fragment]
            mid = len(fragment) // 2
            return verify(fragment[:mid].encode()) + verify(fragment[mid:].encode())
        return [fragment for chunk in chunks for fragment in verify(chunk)]

    def windows(rows, arm):
        tokenizer = recency if arm == "recency" else baseline
        blocks = []
        for _, group, text in rows:
            for fragment in segments(text):
                ids = tokenizer.encode(fragment)
                if len(ids) > context:
                    # La subdivisión común debe caber en todos los brazos.
                    raise ValueError("Un fragmento común excede el contexto")
                if tokenizer.decode(ids) != fragment:
                    raise ValueError("Falló reconstrucción")
                inputs = [bos, *ids[:-1]]
                options = candidate_rows(inputs[:1], ids) if arm == "copy_head" else None
                blocks.append((inputs, ids, options, group_index.get(group, -1)))
        return blocks

    def mini_batches(blocks):
        for start in range(0, len(blocks), batch_size):
            rows = blocks[start:start + batch_size]
            width = max(len(row[1]) for row in rows)
            x = np.full((len(rows), width), bos, dtype=np.int64)
            y = x.copy()
            mask = np.zeros((len(rows), width, len(slots)), dtype=bool)
            jumps = {}
            for index, (inputs, target, options, _) in enumerate(rows):
                x[index, :len(inputs)] = inputs
                y[index, :len(target)] = target
                if options is None:
                    continue
                for pos, available in enumerate(options):
                    for slot, emitted in available:
                        mask[index, pos, slot] = True
                        end = pos + len(emitted)
                        if tuple(target[pos:end]) == emitted:
                            key = (pos, end)
                            if key not in jumps:
                                jumps[key] = np.full(len(rows), -1, dtype=np.int64)
                            if jumps[key][index] != -1:
                                raise ValueError("Ruta de copia duplicada")
                            jumps[key][index] = slot
            yield x, y, mask, jumps, [row[3] for row in rows]

    def losses(model, batch, copy_head):
        x, y, mask, jumps, _ = batch
        targets = torch.as_tensor(y, device=device)
        logits = model(torch.as_tensor(x, device=device)).float()
        if not copy_head:
            return F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=bos,
                                   reduction="none").sum(dim=1)
        valid = torch.as_tensor(mask, device=device)
        word_logits = logits[:, :, :bos + 1]
        copy_logits = logits[:, :, bos + 1:].masked_fill(~valid, -torch.inf)
        logp = torch.cat((word_logits, copy_logits), dim=-1).log_softmax(dim=-1)
        literal_scores = logp[:, :, :bos + 1].gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        literal_scores = literal_scores.masked_fill(targets == bos, 0.0)
        incoming = [[] for _ in range(x.shape[1] + 1)]
        copy_edges = defaultdict(list)
        for (start, end), slots_by_row in jumps.items():
            indices = torch.as_tensor(slots_by_row, device=device)
            score = logp[:, start, bos + 1:].gather(1, indices.clamp_min(0)[:, None]).squeeze(1)
            copy_edges[start].append((end, score.masked_fill(indices < 0, -torch.inf)))
        state = logp.new_zeros(x.shape[0])
        for pos in range(x.shape[1]):
            for end, score in copy_edges[pos]:
                incoming[end].append(state + score)
            incoming[pos + 1].append(state + literal_scores[:, pos])
            state = torch.logsumexp(torch.stack(incoming[pos + 1]), dim=0)
        return -state

    cfg = lm.GPTConfig(bos + 1, layers=2, heads=4, width=128, context=context)
    arms = ("bpe", "copy_head", "recency")
    prepared = {}
    for arm in arms:
        started = perf_counter()
        batches = list(mini_batches(windows(train, arm)))
        evaluation = list(mini_batches(windows(eval_rows, arm)))
        per_position = lm.GPT(cfg).train_flops_per_token()
        if arm == "copy_head":
            per_position += 6 * cfg.width * len(slots)
        prepared[arm] = (batches, evaluation, per_position, perf_counter() - started)
    target = min(epochs * sum(batch[0].size for batch in batches) * per_position
                 for batches, _, per_position, _ in prepared.values())
    report = {"comparison": "equal_estimated_model_flops", "history": "shared_text_fragments",
              "target_flops": target, "epochs_cap": epochs, "train": fingerprint(train),
              "evaluation": fingerprint(eval_rows), "verification_groups": groups, "models": {}}
    for arm in arms:
        started = perf_counter()
        training, evaluation, per_position, prep_seconds = prepared[arm]
        planned = []
        positions = 0
        for batch in training * epochs:
            left = target // per_position - positions
            x, y, mask, jumps, labels = batch
            rows = min(len(x), left // x.shape[1])
            if rows == 0:
                break
            planned.append((x[:rows], y[:rows], mask[:rows],
                            {key: value[:rows] for key, value in jumps.items()}, labels[:rows]))
            positions += rows * x.shape[1]
            if rows < len(x):
                break
        actual_flops = positions * per_position
        if not args.smoke and (target - actual_flops) / target > 0.01:
            raise ValueError("El corte difiere más de 1 % del presupuesto común")
        byte_lengths = lm.token_byte_lengths(recency if arm == "recency" else baseline)
        train_bytes = sum(int(byte_lengths[batch[1]].sum()) for batch in planned)
        train_tokens = sum(int(np.count_nonzero(batch[1] != bos)) for batch in planned)
        matched = sum(int((slots_by_row >= 0).sum()) for _, _, _, jumps, _ in evaluation
                      for slots_by_row in jumps.values())
        print(f"{arm}: {len(training)} batches por época, {matched} rutas de copia en evaluación", flush=True)
        for seed in ((0,) if args.smoke else (0, 1, 2)):
            torch.manual_seed(seed)
            torch.set_num_threads(2)
            cls = CopyGPT if arm == "copy_head" else lm.GPT
            network = cls(cfg).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            optimizer = torch.optim.AdamW(network.parameters(), lr=0.001)
            began = perf_counter()
            for batch in planned:
                optimizer.zero_grad(set_to_none=True)
                loss = losses(network, batch, arm == "copy_head").sum() / np.count_nonzero(batch[1] != bos)
                if not torch.isfinite(loss):
                    raise ValueError("Pérdida no finita")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()
            train_seconds = perf_counter() - began
            by_group = [0.0] * len(groups)
            network.eval()
            with torch.inference_mode():
                for batch in evaluation:
                    bit_cost = losses(network, batch, arm == "copy_head").cpu().tolist()
                    for group, nats in zip(batch[4], bit_cost):
                        by_group[group] += nats / math.log(2)
            row = {"seed": seed, "bpb": sum(by_group) / report["evaluation"]["bytes"],
                   "bits_by_group": by_group, "training_positions": positions, "train_tokens": train_tokens,
                   "train_bytes": train_bytes, "estimated_model_flops": actual_flops,
                   "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
                   "preparation_seconds": prep_seconds,
                   "parameters": sum(p.numel() for p in network.parameters()), "train_seconds": train_seconds}
            report["models"].setdefault(arm, []).append(row)
            print(arm, seed, row["bpb"], flush=True)
        print(f"{arm}: {perf_counter() - started:.1f} s totales", flush=True)
    if not args.smoke and len(groups) >= 2:
        report["contrasts"] = {}
        for arm, reference in (("copy_head", "bpe"), ("recency", "bpe"), ("recency", "copy_head")):
            arrays = [[row["bits_by_group"] for row in report["models"][method]]
                      for method in (arm, reference)]
            report["contrasts"][f"{arm}/{reference}"] = bootstrap.assess_ratio(
                *arrays, unit="grupo", replicates=10000, seed=20261121)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Resultados: {args.out}", flush=True)


if __name__ == "__main__":
    main()
