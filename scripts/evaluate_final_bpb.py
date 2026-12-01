"""Abrir la cohorte final una sola vez y evaluar sobre ella los checkpoints auditados (#18).

Etapas, en este orden:

1. Sin opciones: verificar las 14 entradas de checkpoint contra la auditoría de
   desarrollo y el SHA del archivo de test, sin leer su texto. No abre nada.
2. `--open`: además del paso 1, pasar el gate de `configs/final_evaluation_v1.json`
   y persistir el recibo de apertura junto con el consumo de la cohorte. Se hace
   una sola vez; una segunda apertura se rechaza.
3. `--execute`: cargar la cohorte consumida y guardar, por checkpoint, las
   pérdidas por token y los bits por documento en `outputs/final_evaluation_v1/runs/`.
   Si se interrumpe, al repetir el comando se retoman solo las entradas que faltan.
4. `--analyze`: en CPU, calcular desde esas pérdidas T2 (BPB), el margen de
   tokens, H2 (CV de la pérdida) y T3 de números, con los parámetros fijados
   antes de abrir. Escribe `outputs/final_evaluation_v1/bpb.json`.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import final_evaluation
from information_guided_bpe.survey.scale_run import file_sha256

OUTPUT = ROOT / "outputs/final_evaluation_v1"
CONTROLS = ("bpe_a", "dispersion")


def read(path):
    return json.loads((ROOT / path).read_bytes())


def test_file_sha256() -> str:
    """Hash del archivo de la cohorte; no interpreta su contenido."""
    digest = hashlib.sha256()
    with (ROOT / final_evaluation.TEST_PATH).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def run_folder(entry) -> Path:
    return OUTPUT / "runs" / entry["policy"] / entry["cell"]


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def score(plan, documents, groups, *, device, batch_size):
    """Pérdidas por token de cada checkpoint, con la misma codificación y ventanas que desarrollo."""
    import numpy as np
    import torch

    from information_guided_bpe.lm import GPT, GPTConfig, token_byte_lengths
    from information_guided_bpe.survey import bootstrap, token_losses, tokenizers

    sizes = np.array([len(text.encode("utf-8")) for text in documents], dtype=np.int64)
    receipts = []
    last_tokenizer = None
    for entry in sorted(plan, key=lambda item: (str(item["tokenizer"]), item["cell"], item["policy"])):
        folder = run_folder(entry)
        if (folder / "receipt.json").exists():
            receipts.append(json.loads((folder / "receipt.json").read_text()))
            continue
        tick = time.perf_counter()
        if entry["tokenizer"] != last_tokenizer:
            last_tokenizer = entry["tokenizer"]
            tokenizer = tokenizers.load_tokenizer(last_tokenizer)
            stream = tokenizers.encode_documents(tokenizer, documents)
            lengths = token_byte_lengths(tokenizer)
        saved = torch.load(entry["model"], map_location="cpu", weights_only=True)
        model = GPT(GPTConfig(**saved["config"]))
        model.load_state_dict(saved["state_dict"])
        del saved
        model.to(device)
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        records = token_losses.evaluate_tokens(model, stream, lengths, batch_size, device, verify=True)
        del model
        token_losses.check_records(records, sizes.tolist())
        bits, _ = bootstrap.per_document_bits(records, len(documents))
        if not np.isfinite(bits).all():
            raise ValueError(f"Pérdidas inválidas en {entry['cell']}")
        folder.mkdir(parents=True, exist_ok=True)
        token_losses.save_records(folder / "token_losses.npz", records, cell=entry["cell"], policy=entry["policy"])
        np.savez_compressed(folder / "doc_bits.npz", bits=bits, bytes=sizes, group=np.asarray(groups, dtype=str))
        receipt = {"cell": entry["cell"], "policy": entry["policy"], "model_sha256": entry["model_sha256"],
                   "tokenizer": str(Path(entry["tokenizer"]).name), "bpb": float(bits.sum() / sizes.sum()),
                   "tokens": int(len(records["loss_bits"])), "loss_cv": token_losses.loss_cv(records),
                   "bytes": int(sizes.sum()), "seconds": time.perf_counter() - tick, "device": str(device),
                   "torch": str(torch.__version__), "batch_size": batch_size,
                   "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if str(device).startswith("cuda") else None,
                   "files": {name: file_sha256(folder / name)
                             for name in ("token_losses.npz", "doc_bits.npz")}}
        # El recibo se publica al final: marca la entrada como completa.
        (folder / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        receipts.append(receipt)
        print(f"{entry['policy']} {entry['cell']}: BPB {receipt['bpb']:.6f} en {receipt['seconds']:.0f} s", flush=True)
    return receipts


def analyze(plan, documents, groups, opening) -> dict:
    """Contrastes fijados en `configs/final_evaluation_v1.json`, sin inferencia nueva."""
    import numpy as np

    from information_guided_bpe.survey import bootstrap, categories, h2, scale_categories, token_losses

    config = read(final_evaluation.CONFIG_PATH)["analyses"]
    sizes = np.array([len(text.encode("utf-8")) for text in documents], dtype=np.int64)
    group_ids, inverse = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    t2 = config["t2_bpb"]["bootstrap"]
    h2_seed = 20261121

    loaded = {}
    for entry in plan:
        folder = run_folder(entry)
        receipt = json.loads((folder / "receipt.json").read_text())
        for name, expected in receipt["files"].items():
            if file_sha256(folder / name) != expected:
                raise ValueError(f"{folder / name} cambió después de evaluar")
        records, _ = token_losses.load_records(folder / "token_losses.npz")
        token_losses.check_records(records, sizes.tolist())
        loaded[entry["policy"], entry["cell"]] = (receipt, records)

    def cell(rule, seed, group="main"):
        return f"{group}__v32768__xl__x1__{rule}__s{seed}"

    # Etiquetas de números comunes a todas las reglas: dependen solo del texto.
    labels = [categories.label_bytes(text, {"numbers": categories.numbers}) for text in documents]
    label_sizes = np.array([[len(a), *np.bincount(a, minlength=3)] for a in labels], dtype=np.int64)
    if not (label_sizes[:, 0] == sizes).all():
        raise AssertionError("Las etiquetas no cubren todos los bytes")
    t3_config = {"bootstrap": {"seed": t2["seed"], "replicates": t2["replicates"], "confidence": t2["confidence"]},
                 "examples": {"neutral_bpb": 0.001}}

    result = {"split": "final_test", "documents": len(documents), "groups": len(group_ids), "bytes": int(sizes.sum()),
              "test_sha256": opening["receipt"]["test_sha256"], "runs": [], "t2": {}, "h2": {}, "t3_numbers": {}}
    for (policy, name), (receipt, records) in sorted(loaded.items()):
        result["runs"].append({key: receipt[key] for key in ("cell", "policy", "bpb", "tokens", "loss_cv", "seconds",
                                                             "device", "peak_gpu_bytes", "model_sha256")})
    for policy in ("equal_exposure", read("configs/evaluation_main_v1.json")["compute"]["policy"]):
        bits, moments, categorized = {}, {}, {}
        for rule in ("bpe", "information"):
            rows, moment_rows, category_rows = [], [], []
            for seed in (0, 1, 2):
                _, records = loaded[policy, cell(rule, seed)]
                per_doc, _ = bootstrap.per_document_bits(records, len(documents))
                rows.append(np.bincount(inverse, weights=per_doc, minlength=len(group_ids)))
                doc_moments = h2.document_moments(records, len(documents))
                moment_rows.append(np.stack([np.bincount(inverse, weights=doc_moments[:, k],
                                                         minlength=len(group_ids)) for k in range(3)], axis=1))
                category_rows.append(scale_categories.aggregate_documents(records, labels))
            bits[rule], moments[rule], categorized[rule] = np.stack(rows), np.stack(moment_rows), np.stack(category_rows)
        result["t2"][policy] = bootstrap.assess_ratio(bits["information"], bits["bpe"], unit="grupo",
                                                      confidence=t2["confidence"], replicates=t2["replicates"],
                                                      seed=t2["seed"])
        result["h2"][policy] = h2.assess_cv_ratio(moments["information"], moments["bpe"], replicates=t2["replicates"],
                                                  confidence=t2["confidence"], seed=h2_seed)
        # Solo números es confirmatoria (#32): la tercera categoría queda vacía y se omite.
        result["t3_numbers"][policy] = [row for row in scale_categories.contrast(
            categorized["information"], categorized["bpe"], label_sizes, np.asarray(groups, dtype=str), t3_config,
            {"policy": policy, "split": "final_test"}) if row["category"] != "rare_types"]
    tokens = {rule: loaded["equal_exposure", cell(rule, 0)][0]["tokens"] for rule in ("bpe", "information")}
    result["t1_tokens"] = {"tokens": tokens, "ratio": tokens["information"] / tokens["bpe"],
                           "margin": 1.03, "within_margin": tokens["information"] / tokens["bpe"] < 1.03}
    result["controls"] = [{"rule": rule, "bpb": loaded["equal_exposure", cell(rule, 0, "controls")][0]["bpb"],
                           "tokens": loaded["equal_exposure", cell(rule, 0, "controls")][0]["tokens"],
                           "scope": "una semilla, descriptivo"} for rule in CONTROLS]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True,
                        help="Raíz con outputs/main_streams_v1 y los tokenizadores finales")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--open", action="store_true", help="Registrar la apertura única y el consumo")
    stage.add_argument("--execute", action="store_true", help="Evaluar la cohorte ya consumida")
    stage.add_argument("--analyze", action="store_true", help="Calcular los contrastes desde las pérdidas guardadas")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    scale = read("configs/scale_main_v1.json")
    plan = final_evaluation.verified_checkpoints(
        args.artifacts, scale, read("docs/datos/main_development_v1_results.json")
    )
    for entry in plan:
        entry["model_sha256"] = file_sha256(entry["model"])
    manifest = read(final_evaluation.MANIFEST_PATH)
    if test_file_sha256() != manifest["file_sha256"]:
        raise ValueError("El archivo de test no coincide con el manifiesto aceptado")
    print(f"{len(plan)} entradas de checkpoint verificadas; archivo de test íntegro.")

    if args.open:
        config, dependencies = final_evaluation.load_config(ROOT)
        opened_at = datetime.now(timezone.utc).isoformat()
        path = final_evaluation.record_opening(ROOT, config, dependencies,
                                               opened_by=config["authorization"]["opened_by"], opened_at=opened_at)
        print(f"Apertura registrada en {path.relative_to(ROOT)} ({opened_at})")
        return
    if not (args.execute or args.analyze):
        return

    opening = read(final_evaluation.OPENING_PATH)
    documents, groups = final_evaluation.load_opened_documents(ROOT)
    if args.execute:
        import torch
        if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA no está disponible")
        started = time.perf_counter()
        receipts = score(plan, documents, groups, device=args.device, batch_size=scale["batch_size"])
        print(f"{len(receipts)} entradas evaluadas; {time.perf_counter() - started:.0f} s en esta invocación")
        return

    output = OUTPUT / "bpb.json"
    if output.exists():
        raise FileExistsError("Ya existe un resultado final de BPB")
    started = time.perf_counter()
    result = analyze(plan, documents, groups, opening)
    result["opening_sha256"] = final_evaluation.sha256_json(opening)
    result["analysis_seconds"] = time.perf_counter() - started
    result["analysis_peak_rss_bytes"] = peak_rss_bytes()
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(output)


if __name__ == "__main__":
    main()
