"""Ronda 1 del piloto separado de tokenización. Ejecutar con --help."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from information_guided_bpe.survey import cohesion, engine
from information_guided_bpe.survey.late_supermerges import extend
from information_guided_bpe.survey.minimum_path import prune_substrings, refine, substring_seed
from information_guided_bpe.survey.bounded_pretokens import BoundedPretokens, mapped_blocks, mapped_trailing
from information_guided_bpe.survey.conditional_path import fit_conditionals
from information_guided_bpe.survey.title_case import TitleCase, case_parts
from information_guided_bpe.survey.utf8_alphabet import UNUSED, Utf8Alphabet
from information_guided_bpe.survey.equal_length_sampling import sampler
from information_guided_bpe.survey.greedy_cover import cover, cover_with_resegmentation, replace_rare_pieces

VOCAB = 768
LATE = 96
TRAIN_BYTES = 512 * 1024
EVAL_BYTES = 128 * 1024
NAME = "ronda1-cohesion-superfusiones-v1"
MINIMUM_PATH_ROUND = "ronda2-dispersion-minimum-path-v1"
BOUNDED_ROUND = "ronda3-pretokens-acotados-minimum-path-v1"
REPLACEMENT_ROUND = "ronda4-poda-costo-reemplazo-v1"
TRAILING_ROUND = "ronda5-espacio-final-minimum-path-v1"
CONDITIONAL_ROUND = "ronda6-camino-condicional-v1"
SUBSTRING_ROUND = "ronda7-subcadenas-y-poda-v1"
COVER_ROUND = "ronda8-cobertura-con-anclas-v1"
RESEGMENT_ROUND = "ronda9-cobertura-resegmentada-v1"
COVER_CONDITIONAL_ROUND = "ronda10-cobertura-camino-condicional-v1"
COVER_COHESION_ROUND = "ronda11-cobertura-cohesion-v1"
COVER_REPLACE_ROUND = "ronda12-cobertura-y-reemplazo-v1"
TITLE_CASE_ROUND = "ronda13-cobertura-y-mayuscula-v1"
ADAPTIVE_CASE_ROUND = "ronda14-cobertura-y-mayuscula-adaptativa-v1"
UTF8_ROUND = "ronda15-cobertura-alfabeto-utf8-v1"
SAMPLING_ROUND = "ronda16-cobertura-y-muestreo-v1"
EXACT_COVER_ROUND = "ronda17-cobertura-exacta-y-candidatas-v1"
BALANCED_COVER_ROUND = "ronda18-cobertura-ponderada-grupos-v1"
BALANCED_POOL_ROUND = "ronda19-candidatas-y-cobertura-ponderadas-v1"
MORE_TOKENIZER_DATA_ROUND = "ronda20-cobertura-ponderada-mas-datos-v1"
POOL_CONFIRMATION_ROUND = "ronda21-confirmacion-lista-ponderada-v1"


def partition(path, budget, cohort, *, excluded_groups=()):
    rows = []
    size = 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            group = row["group"]
            if group in excluded_groups:
                continue
            if cohort != "train":
                fold = hashlib.sha256(f"{NAME}:{group}".encode()).digest()[0] % 2
                if fold != (cohort == "verification"):
                    continue
            text = row["texts"]["en"]
            length = len(text.encode())
            if not 0 < length <= 16384:
                continue
            rows.append((row["id"], group, text))
            size += length
            if size >= budget:
                return rows
    raise ValueError(f"Presupuesto de datos incompleto en {cohort}")


def fingerprint(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    return {"sha256": digest.hexdigest(), "documents": len(rows),
            "bytes": sum(len(text.encode()) for _, _, text in rows),
            "groups": len({group for _, group, _ in rows})}


def check(tokenizer, rows):
    if len(tokenizer.vocabulary) != VOCAB:
        raise ValueError("Vocabulario incompleto")
    used = Counter()
    for text in [row[2] for row in rows] + ["", "aaaaaa", "árbol 🌳 漢字", "a\t b\n\r\x00",
                                          "An Apple AND an iPhone, Éire."]:
        ids = tokenizer.encode(text)
        if ids != tokenizer.encode(text) or tokenizer.decode(ids) != text:
            raise ValueError("Fallo de determinismo o reversibilidad")
        if any(not 0 <= token < VOCAB for token in ids):
            raise ValueError("ID fuera del vocabulario")
        if sum(len(tokenizer.vocabulary[token]) for token in ids) != len(text.encode()):
            raise ValueError("La longitud del flujo difiere de los bytes originales")
    for _, _, text in rows:
        used.update(tokenizer.encode(text))
    return {"tokens": used.total(), "pieces_used": len(used),
            "pieces_used_once": sum(count == 1 for count in used.values()),
            "vocabulary": len(tokenizer.vocabulary),
            "vocabulary_sha256": hashlib.sha256(
                json.dumps([p.hex() for p in tokenizer.vocabulary]).encode()).hexdigest(),
            "late_tokens": sum(count for token, count in used.items()
                               if hasattr(tokenizer, "base") and token >= VOCAB - LATE)}


def train_models(tokenizers, train_rows, eval_rows, seeds, *, augmented=False, reuse=None):
    import torch
    from information_guided_bpe import lm
    from information_guided_bpe.survey import bootstrap, categories, token_losses

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    eval_groups = [group for _, group, _ in eval_rows]
    groups = {group: index for index, group in enumerate(sorted(set(eval_groups)))}
    exposures = 2 * fingerprint(train_rows)["bytes"]
    config = lm.GPTConfig(VOCAB + 1, context=64, layers=2, heads=4, width=96)
    labels = [categories.label_bytes(text, {"números": categories.numbers})
              for _, _, text in eval_rows]
    summaries = {}
    matrices = {}
    compute_matrices = {}
    group_indices = [groups[group] for group in eval_groups]
    document_sizes = [len(text.encode()) for _, _, text in eval_rows]

    def evaluate_by_group(model, stream, lengths):
        records = token_losses.evaluate_tokens(model, stream, lengths, device="cpu")
        zero_width = np.flatnonzero(records["byte_end"] == records["byte_start"])
        if zero_width.size:
            following = zero_width + 1
            if (following[-1] == len(records["doc"])
                    or np.any(records["doc"][zero_width] != records["doc"][following])
                    or np.intersect1d(zero_width, following).size):
                raise ValueError("Marcador sin una pieza de texto posterior")
            np.add.at(records["loss_bits"], following, records["loss_bits"][zero_width])
            keep = records["byte_end"] > records["byte_start"]
            records = {key: values[keep] for key, values in records.items()}
        token_losses.check_records(records, document_sizes)
        doc_bits, _ = bootstrap.per_document_bits(records, len(eval_rows))
        return records, np.bincount(group_indices, weights=doc_bits, minlength=len(groups))

    for name, tokenizer in tokenizers.items():
        if reuse is not None and name in reuse:
            rows = reuse[name]
            summaries[name] = rows
            matrices[name] = [np.asarray(row["bits_by_group"]) for row in rows]
            compute_matrices[name] = matrices[name] if name == "bpe" else []
            continue
        lengths = lm.token_byte_lengths(tokenizer)
        train_stream, eval_stream = [
            np.fromiter((token for _, _, text in rows
                         for token in [VOCAB, *tokenizer.encode(text)]), dtype=np.int64)
            for rows in (train_rows, eval_rows)]
        summaries[name] = []
        matrices[name] = []
        compute_matrices[name] = []
        for i, seed in enumerate(seeds):
            started = perf_counter()
            model_train_stream = train_stream
            changes = 0
            if augmented:
                second = train_stream
                if name in ("sampling", "combined"):
                    encode = sampler(tokenizer, seed + 20261201)
                    encoded = []
                    for _, _, doc in train_rows:
                        alternate = encode(doc)
                        canonical = tokenizer.encode(doc)
                        if len(alternate) != len(canonical) or tokenizer.decode(alternate) != doc:
                            raise ValueError("El muestreo alteró longitud o bytes")
                        changes += sum(a != b for a, b in zip(alternate, canonical))
                        encoded.extend([VOCAB, *alternate])
                    second = np.array(encoded, dtype=np.int64)
                model_train_stream = np.concatenate((train_stream, second))
            model = lm.piece_initialized_gpt(config, tokenizer.vocabulary, seed)
            cutoff = None if name == "bpe" else summaries["bpe"][i]["final"]["train_flops"]
            training = lm.TrainConfig(exposures, batch_size=16, learning_rate=0.001,
                                      evaluations=1, seed=seed, sampling="sequential_epochs",
                                      comparison_flops=cutoff)
            def record_crossing(checkpoint, row):
                if row["train_flops"] / cutoff - 1 <= 0.01:
                    _, bits = evaluate_by_group(checkpoint, eval_stream, lengths)
                    compute_matrices[name].append(bits)

            history = lm.train(model, model_train_stream, eval_stream, lengths, training, device="cpu",
                               on_compute_comparison=record_crossing if cutoff is not None else None)
            records, group_bits = evaluate_by_group(model, eval_stream, lengths)
            matrices[name].append(group_bits)
            if name == "bpe":
                compute_matrices[name].append(group_bits)
            final = history[-1]
            if final["train_bytes"] != exposures:
                raise ValueError("La exposición final difiere del presupuesto")
            crossing = (final if name == "bpe" else
                        next((row for row in history if row["compute_comparison"]), None))
            baseline_flops = cutoff if cutoff is not None else final["train_flops"]
            gap = None if crossing is None else crossing["train_flops"] / baseline_flops - 1
            summaries[name].append({"seed": seed, "seconds": perf_counter() - started,
                                    "augmented_positions": changes,
                                    "final": final, "first_compute_crossing": crossing,
                                    "compute_relative_overshoot": gap,
                                    "equal_compute_eligible": gap is not None and gap <= 0.01,
                                    "categories": categories.aggregate_by_category(
                                        records, labels, ("números",)),
                                    "bits_by_group": group_bits.tolist()})
    comparisons = {method: (method, "bpe") for method in tokenizers if method != "bpe"}
    comparisons.update({f"combined_vs_{method}": ("combined", method)
                        for method in tokenizers if method not in ("bpe", "combined")})

    def compare(group_matrices):
        results = {}
        for label, (variant, baseline) in comparisons.items():
            bits, reference = group_matrices[variant], group_matrices[baseline]
            if len(bits) != len(seeds) or len(reference) != len(seeds):
                results[label] = None
            elif len(seeds) == 3:
                results[label] = bootstrap.assess_ratio(
                    bits, reference, unit="grupo", replicates=10000, seed=20261121)
            else:
                results[label] = {"ratio": float(np.sum(bits) / np.sum(reference))}
        return results

    contrasts = compare(matrices)
    combined = contrasts["combined"]
    decision = {"relative_reduction_pct": 100 * (1 - combined["ratio"]),
                "point_at_least_two_pct": combined["ratio"] <= 0.98}
    if len(seeds) == 3:
        upper = combined["conservative"]["upper"]
        decision["conservative_supports_improvement"] = upper < 1
        decision["conservative_supports_two_pct"] = upper <= 0.98
    return {"torch": torch.__version__, "models": summaries, "contrasts": contrasts,
            "equal_compute_contrasts": compare(compute_matrices),
            "groups": sorted(groups), "train_byte_budget": exposures, "decision": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directorio con train y model_dev autorizados")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("intrinsic", "development", "development-replication", "verification"),
                        required=True)
    rounds = {1: NAME, 2: MINIMUM_PATH_ROUND, 3: BOUNDED_ROUND, 4: REPLACEMENT_ROUND,
              5: TRAILING_ROUND, 6: CONDITIONAL_ROUND, 7: SUBSTRING_ROUND, 8: COVER_ROUND,
              9: RESEGMENT_ROUND, 10: COVER_CONDITIONAL_ROUND, 11: COVER_COHESION_ROUND,
              12: COVER_REPLACE_ROUND, 13: TITLE_CASE_ROUND, 14: ADAPTIVE_CASE_ROUND, 15: UTF8_ROUND,
              16: SAMPLING_ROUND, 17: EXACT_COVER_ROUND, 18: BALANCED_COVER_ROUND, 19: BALANCED_POOL_ROUND,
              20: MORE_TOKENIZER_DATA_ROUND, 21: POOL_CONFIRMATION_ROUND}
    parser.add_argument("--round", type=int, choices=rounds, default=1)
    parser.add_argument("--development-result", type=Path)
    parser.add_argument("--prior-verification", type=Path, action="append", default=[])
    parser.add_argument("--reuse-development", type=Path)
    args = parser.parse_args()
    round_name = rounds[args.round]
    fresh_verification = args.stage == "verification" and args.round >= 19
    if args.stage in ("verification", "development-replication"):
        if args.development_result is None:
            parser.error("La verificación exige el resultado de desarrollo")
        dev = json.loads(args.development_result.read_text(encoding="utf-8"))
        expected_stage = "development-replication" if fresh_verification else "development"
        previous_pool_screen = args.round == 21 and args.stage == "development-replication"
        expected_round = MORE_TOKENIZER_DATA_ROUND if previous_pool_screen else round_name
        contrast_name = "balanced_pool" if previous_pool_screen else "combined"
        if (dev["stage"] != expected_stage or dev["round"] != expected_round
                or dev["prediction"]["contrasts"][contrast_name]["ratio"] > 0.98):
            parser.error("La combinación no superó el filtro de BPB en desarrollo")
    excluded = set()
    if fresh_verification:
        prior = [json.loads(path.read_text(encoding="utf-8")) for path in args.prior_verification]
        required_receipts = {
            BALANCED_COVER_ROUND: "8f9d31217622aba27e324dab4dad8b1d7b56856d93b1741a3327067ed4c236f2",
        }
        if args.round > 19:
            required_receipts[BALANCED_POOL_ROUND] = (
                "6192ee2802c8a337c196b91d3353219ddb09aa48f8907f6c824cdb82358f82b5")
        if args.round > 20:
            required_receipts[MORE_TOKENIZER_DATA_ROUND] = (
                "492bbc21a43e93e04cee3525842c47aee1fdeb524f48831c068511a8e34eb265")
        for prior_round, digest in required_receipts.items():
            if not any(record["stage"] == "verification" and record["round"] == prior_round
                       and record["evaluation"]["sha256"] == digest for record in prior):
                parser.error(f"Falta el registro de grupos consumidos en {prior_round}")
        for record in prior:
            if record["stage"] != "verification" or len(record["prediction"]["groups"]) != record["evaluation"]["groups"]:
                parser.error("Registro previo de verificación inválido")
            excluded.update(record["prediction"]["groups"])
    if args.stage != "intrinsic":
        try:
            import torch
        except ImportError as error:
            parser.exit(1, f"PyTorch CPU no disponible: {error}\n")
    started = perf_counter()
    train_rows = partition(args.data / "train.jsonl", TRAIN_BYTES, "train")
    tokenizer_rows = (partition(args.data / "train.jsonl", 2 * TRAIN_BYTES, "train")
                      if args.round in (20, 21) else train_rows)
    cohort = "verification" if args.stage == "verification" else "development"
    if args.stage in ("verification", "development-replication"):
        development_rows = partition(args.data / "model_dev.jsonl", EVAL_BYTES, "development")
        if (fingerprint(train_rows) != dev["train"] or fingerprint(development_rows) != dev["evaluation"]
                or (args.round in (20, 21) and fingerprint(tokenizer_rows) != dev["tokenizer_train"])):
            raise ValueError("Las muestras cambiaron después de la selección")
    evaluation_budget = 4 * EVAL_BYTES if args.round in (20, 21) and args.stage == "verification" else EVAL_BYTES
    eval_rows = partition(args.data / "model_dev.jsonl", evaluation_budget, cohort, excluded_groups=excluded)
    eval_groups = {group for _, group, _ in eval_rows}
    if eval_groups & {group for _, group, _ in tokenizer_rows}:
        raise ValueError("Hay grupos compartidos entre train y evaluación")
    if args.stage == "verification" and eval_groups & {group for _, group, _ in development_rows}:
        raise ValueError("Hay grupos compartidos entre desarrollo y verificación")
    texts = [text for _, _, text in tokenizer_rows]
    groups = [group for _, group, _ in tokenizer_rows]
    scheme = {"pretokenization": "gpt2"}
    signal_start = perf_counter()
    signal = cohesion.crossfit_cohesion(texts, groups, order=3, **scheme) if args.round in (1, 11) else None
    signal_seconds = perf_counter() - signal_start
    tokenizers = {}
    timings = {}
    arms = (("bpe", "bpe"), ("cohesion", "cohesion"), ("late", "bpe"), ("combined", "cohesion"))
    if args.round == 2:
        arms = (("bpe", "bpe"), ("dispersion", "dispersion"),
                ("minimum_path", "bpe"), ("combined", "dispersion"))
    if args.round == 3:
        arms = (("bpe", "bpe"), ("bounded", "bpe"), ("minimum_path", "bpe"), ("combined", "bpe"))
        bounded_texts = [block for text in texts for block in mapped_blocks(text)]
    if args.round == 4:
        arms = (("bpe", "bpe"), ("minimum_path", "bpe"), ("replacement", "bpe"), ("combined", "bpe"))
    if args.round == 5:
        arms = (("bpe", "bpe"), ("trailing", "bpe"), ("minimum_path", "bpe"), ("combined", "bpe"))
        bounded_texts = [block for text in texts for block in mapped_trailing(text)]
    if args.round == 6:
        arms = (("bpe", "bpe"), ("conditional", "bpe"), ("minimum_path", "bpe"), ("combined", "bpe"))
    if args.round == 7:
        arms = (("bpe", "bpe"), ("minimum_path", "bpe"), ("substrings", "bpe"), ("combined", "bpe"))
    if args.round in (8, 9):
        arms = (("bpe", "bpe"), ("minimum_path", "bpe"), ("coverage", "bpe"), ("combined", "bpe"))
    if args.round == 10:
        arms = (("bpe", "bpe"), ("conditional", "bpe"), ("coverage", "bpe"), ("combined", "bpe"))
    if args.round == 11:
        arms = (("bpe", "bpe"), ("cohesion", "cohesion"), ("coverage", "bpe"), ("combined", "bpe"))
    if args.round == 12:
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("replacement", "bpe"), ("combined", "bpe"))
    if args.round in (13, 14):
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("case", "bpe"), ("combined", "bpe"))
        normalized = [part.decode() for text in texts for _, part in case_parts(text)]
    if args.round == 15:
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("utf8", "bpe"), ("combined", "bpe"))
    if args.round == 16:
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("sampling", "bpe"), ("combined", "bpe"))
    if args.round == 17:
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("exact", "bpe"),
                ("wide_pool", "bpe"), ("combined", "bpe"))
    if args.round == 18:
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("wide_pool", "bpe"),
                ("balanced", "bpe"), ("combined", "bpe"))
    if args.round in (19, 20, 21):
        arms = (("bpe", "bpe"), ("coverage", "bpe"), ("balanced_pool", "bpe"),
                ("balanced_gain", "bpe"), ("combined", "bpe"))
        if args.round == 21:
            arms = (("bpe", "bpe"), ("coverage", "bpe"), ("balanced_gain", "bpe"),
                    ("dual_balance", "bpe"), ("combined", "bpe"))
        if args.stage == "development-replication":
            arms = (("bpe", "bpe"), ("combined", "bpe"))
    for name, rule in arms:
        start = perf_counter()
        if args.round in (19, 20, 21) and name != "bpe":
            candidate_balance = ("combined", "dual_balance") if args.round == 21 else ("balanced_pool", "combined")
            gain_balance = ("balanced_gain", "dual_balance") if args.round == 21 else ("balanced_gain", "combined")
            tokenizers[name] = cover_with_resegmentation(
                texts, VOCAB, groups=groups if name != "coverage" else None,
                balance_candidates=name in candidate_balance, balance_gain=name in gain_balance)
            timings[name] = perf_counter() - start
            continue
        if args.round == 18 and name != "bpe":
            tokenizers[name] = cover_with_resegmentation(
                texts, VOCAB, pool=8192 if name in ("wide_pool", "combined") else 4096,
                groups=groups if name in ("balanced", "combined") else None)
            timings[name] = perf_counter() - start
            continue
        if args.round == 17 and name != "bpe":
            tokenizers[name] = cover_with_resegmentation(
                texts, VOCAB, pool=8192 if name in ("wide_pool", "combined") else 4096,
                exact_repeats=name in ("exact", "combined"))
            timings[name] = perf_counter() - start
            continue
        if args.round == 16 and name != "bpe":
            if name == "coverage":
                tokenizers[name] = cover_with_resegmentation(texts, VOCAB)
            else:
                tokenizers[name] = tokenizers["coverage" if name == "combined" else "bpe"]
                probe = sampler(tokenizers[name], 20261201)
                replay = sampler(tokenizers[name], 20261201)
                for doc in texts[:12]:
                    ids = probe(doc)
                    if (ids != replay(doc) or len(ids) != len(tokenizers[name].encode(doc))
                            or tokenizers[name].decode(ids) != doc):
                        raise ValueError("Fallo del muestreo de longitud fija")
            timings[name] = perf_counter() - start
            continue
        if args.round == 15 and name != "bpe":
            target = VOCAB if name == "coverage" else VOCAB + len(UNUSED)
            if name == "utf8":
                tokenizer = engine.train_incremental(texts, target - 256, pretokenization="gpt2")
            else:
                tokenizer = cover_with_resegmentation(texts, target)
            tokenizers[name] = tokenizer if name == "coverage" else Utf8Alphabet.wrap(tokenizer)
            timings[name] = perf_counter() - start
            continue
        if args.round in (13, 14) and name != "bpe":
            if name == "coverage":
                tokenizer = cover_with_resegmentation(texts, VOCAB)
            elif name == "case":
                tokenizer = TitleCase.wrap(engine.train_incremental(
                    normalized, VOCAB - 257, pretokenization="gpt2"), adaptive=args.round == 14)
            else:
                tokenizer = TitleCase.wrap(cover_with_resegmentation(normalized, VOCAB - 1),
                                           adaptive=args.round == 14)
            tokenizers[name] = tokenizer
            timings[name] = perf_counter() - start
            continue
        if args.round == 12 and name != "bpe":
            if name == "coverage":
                tokenizer = cover_with_resegmentation(texts, VOCAB)
            else:
                seed = tokenizers["coverage"] if name == "combined" else tokenizers["bpe"]
                tokenizer = replace_rare_pieces(seed, texts)
            tokenizers[name] = tokenizer
            timings[name] = perf_counter() - start
            continue
        if args.round == 11 and name in ("coverage", "combined"):
            models = signal.models if name == "combined" else ()
            tokenizers[name] = cover_with_resegmentation(texts, VOCAB, cohesion_models=models)
            timings[name] = perf_counter() - start
            continue
        if args.round == 10 and name in ("coverage", "combined"):
            if name == "coverage":
                tokenizers[name] = cover_with_resegmentation(texts, VOCAB)
            else:
                tokenizers[name] = fit_conditionals(tokenizers["coverage"], texts)
            timings[name] = perf_counter() - start
            continue
        if args.round == 7 and name in ("substrings", "combined"):
            seed = substring_seed(texts, (VOCAB - 256) * (8 if name == "combined" else 1))
            tokenizers[name] = prune_substrings(seed, texts, VOCAB) if name == "combined" else seed
            timings[name] = perf_counter() - start
            continue
        if args.round in (8, 9) and name in ("coverage", "combined"):
            anchors = engine.train_incremental(texts, 64, pretokenization="gpt2") if name == "combined" else None
            trainer = cover if args.round == 8 else cover_with_resegmentation
            tokenizers[name] = trainer(texts, VOCAB, anchors=anchors)
            timings[name] = perf_counter() - start
            continue
        late = args.round == 1 and name in ("late", "combined")
        minimum_path = args.round in (2, 3, 5, 6, 7, 8, 9) and name in ("minimum_path", "combined")
        minimum_path = minimum_path or (args.round == 4 and name != "bpe")
        bounded = ((args.round == 3 and name in ("bounded", "combined"))
                   or (args.round == 5 and name in ("trailing", "combined")))
        merges = VOCAB - 256
        seed_merges = (merges * 115 + 99) // 100 if minimum_path else merges - (LATE if late else 0)
        if args.round == 4 and minimum_path:
            seed_merges = merges * 2
        arm_texts = bounded_texts if bounded else texts
        arm_scheme = "whitespace" if bounded else scheme["pretokenization"]
        base = engine.train_incremental(arm_texts, seed_merges, rule, groups=None if bounded else groups,
                                        alpha=0.9, cohesion_signal=signal, pretokenization=arm_scheme)
        tokenizers[name] = extend(base, texts, LATE) if late else (
            refine(base, arm_texts, VOCAB, iterations=0 if name == "replacement" else 2,
                   replacement=args.round == 4 and name in ("replacement", "combined")) if minimum_path else base)
        if bounded:
            tokenizers[name] = BoundedPretokens.from_inner(tokenizers[name], trailing=args.round == 5)
        if args.round in (6, 10) and name in ("conditional", "combined"):
            tokenizers[name] = fit_conditionals(tokenizers[name], texts)
        timings[name] = perf_counter() - start
    result = {"stage": args.stage, "round": round_name, "train": fingerprint(train_rows),
              "evaluation": fingerprint(eval_rows), "tokenizer_seconds": timings,
              "signal_seconds": signal_seconds,
              "intrinsic": {name: check(tokenizer, eval_rows) for name, tokenizer in tokenizers.items()}}
    if args.round in (20, 21):
        result["tokenizer_train"] = fingerprint(tokenizer_rows)
    if args.stage != "intrinsic":
        reuse = None
        if args.reuse_development is not None:
            if args.round != 19 or args.stage != "development":
                parser.error("La reutilización está comprobada solo para desarrollo de ronda 19")
            import torch

            source = json.loads(args.reuse_development.read_text(encoding="utf-8"))
            shared = {"bpe": "bpe", "coverage": "coverage", "balanced_gain": "balanced"}
            previous = source["prediction"]
            if (source["round"] != BALANCED_COVER_ROUND or source["stage"] != "development"
                    or source["train"] != result["train"] or source["evaluation"] != result["evaluation"]
                    or previous["torch"] != torch.__version__
                    or previous["groups"] != sorted(eval_groups)
                    or any(source["intrinsic"][old] != result["intrinsic"][new] for new, old in shared.items())
                    or any([row["seed"] for row in previous["models"][old]] != [0] for old in shared.values())):
                raise ValueError("Controles previos incompatibles")
            reuse = {new: previous["models"][old] for new, old in shared.items()}
            result["reused_development"] = {"source_round": source["round"], "arms": shared,
                                            "sha256": hashlib.sha256(args.reuse_development.read_bytes()).hexdigest()}
        seeds = (0, 1, 2) if args.stage in ("verification", "development-replication") else (0,)
        result["prediction"] = train_models(tokenizers, train_rows, eval_rows, seeds,
                                            augmented=args.round == 16, reuse=reuse)
    result["seconds"] = perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
