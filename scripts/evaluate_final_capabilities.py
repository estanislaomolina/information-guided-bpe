"""BLiMP y reversión de cadenas con los checkpoints finales de BPE e información (#18).

Usa los procedimientos congelados en `configs/blimp_eval_v1.json` y
`configs/reversal_eval_v2.json` y los parámetros fijados antes de abrir en
`configs/final_evaluation_v1.json`. Corre después de registrar la apertura.

`--execute` (GPU) guarda un archivo por modelo en
`outputs/final_evaluation_v1/capabilities/` y retoma lo que falte si se
interrumpe. `--analyze` (CPU) calcula la no inferioridad y escribe
`outputs/final_evaluation_v1/capabilities.json`.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import final_evaluation
from information_guided_bpe.survey.scale_run import file_sha256

OUTPUT = ROOT / "outputs/final_evaluation_v1"
RULES, SEEDS = ("bpe", "information"), (0, 1, 2)


def read(path):
    return json.loads((ROOT / path).read_bytes())


def spaced(strings):
    return [" ".join(s) for s in strings]


def reversal_sets():
    """Tarea primaria congelada y conjuntos exploratorios predeclarados, con caracteres separados."""
    from information_guided_bpe.survey import reversal

    config = read("configs/reversal_eval_v2.json")
    spec = config["primary_task"]
    task = reversal.make_grouped_task(spec["seed"], spec["n_train"], spec["n_dev"], spec["n_test"],
                                      alphabet=spec["alphabet"], min_len=spec["min_len"], max_len=spec["max_len"])
    families = {split: [min(s, s[::-1]) for s in task[split]] for split in ("train", "dev", "test")}
    if set(families["train"]) & set(families["test"]) or set(families["dev"]) & set(families["test"]):
        raise AssertionError("Familias de reversión superpuestas")
    raw = {split: list(task[split]) for split in ("train", "dev", "test")}
    for split in ("train", "dev", "test"):
        task[split] = spaced(task[split])
    task["spec"]["serialization"] = "space_separated_characters"
    # Mismo hash que la preparación de la versión 2 (notebook 08, sección 02).
    if reversal.task_sha256(task) != "89885eec69b04db094ca99de1c83ae4ca1326d70545935f89bd34d924efac41f":
        raise ValueError("La tarea de reversión no coincide con la congelada")
    length = config["length_generalization"]
    extra = {
        "length_7_12": spaced(reversal.make_task(length["seed"], 1, length["n_test"], alphabet=length["alphabet"],
                                                 min_len=length["min_len"], max_len=length["max_len"])["test"]),
        "unicode": spaced(reversal.make_task(spec["seed"], 1, spec["n_test"], alphabet=config["unicode"]["alphabet"],
                                             min_len=spec["min_len"], max_len=spec["max_len"])["test"]),
    }
    return config, task, raw, families, extra


def load_model(path, device):
    import torch

    from information_guided_bpe.lm import GPT, GPTConfig

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**saved["config"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device)


def execute(plan, device):
    import numpy as np
    import torch

    from information_guided_bpe.survey import blimp, reversal, tokenizers

    folder = OUTPUT / "capabilities"
    folder.mkdir(parents=True, exist_ok=True)
    blimp_config = read("configs/blimp_eval_v1.json")
    manifest = read(blimp_config["dataset"]["manifest"])
    if manifest["archive_sha256"] != blimp_config["dataset"]["archive_sha256"]:
        raise ValueError("El BLiMP local no es el congelado")
    pairs = blimp.load_pairs(ROOT / blimp_config["dataset"]["root"], **blimp_config["loader_options"])
    if len(pairs) != blimp_config["dataset"]["pairs"]:
        raise ValueError("Cantidad de pares de BLiMP incompatible")
    config, task, _, _, extra = reversal_sets()
    settings = config["finetune"]
    finals = {entry["cell"]: entry for entry in plan if entry["policy"] == "equal_exposure"}

    for rule in RULES:
        tokenizer = tokenizers.load_tokenizer(finals[f"main__v32768__xl__x1__{rule}__s0"]["tokenizer"])
        for seed in SEEDS:
            entry = finals[f"main__v32768__xl__x1__{rule}__s{seed}"]
            target = folder / f"{rule}_s{seed}.json"
            if target.exists():
                continue
            model_sha = file_sha256(entry["model"])
            row = {"rule": rule, "seed": seed, "cell": entry["cell"], "model_sha256": model_sha, "device": device,
                   "torch": str(torch.__version__)}
            tick = time.perf_counter()
            model = load_model(entry["model"], device)
            scores = blimp.score_pairs(blimp.gpt_scorer(model, tokenizer, device=device, batch_size=64), pairs)
            row["blimp"] = {"correct": blimp.correct_vector(scores).tolist(),
                            "correct_per_byte": blimp.correct_vector(scores, per_byte=True).tolist(),
                            "summary": blimp.summarize(pairs, scores), "seconds": time.perf_counter() - tick}
            del model
            gc.collect()
            runs = [("task", reversal.training_pairs(task["train"]))]
            if rule == "bpe":
                runs.append(("shuffled_control", reversal.shuffled_pairs(task["train"], seed)))
            row["reversal"] = {}
            for name, training in runs:
                tick = time.perf_counter()
                model = load_model(entry["model"], device)
                fit = reversal.finetune(model, tokenizer, training, steps=settings["steps"],
                                        batch_size=settings["batch_size"], learning_rate=settings["learning_rate"],
                                        warmup_fraction=settings["warmup_fraction"],
                                        weight_decay=settings["weight_decay"], seed=seed, device=device)
                splits = {"dev": task["dev"]} if name == "shuffled_control" else {"dev": task["dev"], "test": task["test"], **extra}
                scored = {}
                for split, strings in splits.items():
                    answers = reversal.generate_answers(model, tokenizer, strings, device=device, batch_size=64)
                    result = reversal.score_answers(strings, answers)
                    scored[split] = {"correct": result["correct"].tolist(), "exact_match": result["exact_match"],
                                     "per_character": result["per_character"]}
                row["reversal"][name] = {"receipt": fit["receipt"], "final_loss": fit["losses"][-1],
                                         "scores": scored, "seconds": time.perf_counter() - tick}
                del model
                gc.collect()
            target.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{rule} s{seed}: BLiMP {row['blimp']['summary']['accuracy']:.4f}, "
                  f"reversión test {row['reversal']['task']['scores']['test']['exact_match']:.3f}", flush=True)
    # Control de longitud del tokenizador: no depende del modelo.
    control = folder / "token_count_control.json"
    if not control.exists():
        rows = {}
        for rule in RULES:
            tokenizer = tokenizers.load_tokenizer(finals[f"main__v32768__xl__x1__{rule}__s0"]["tokenizer"])
            rows[rule] = float(np.mean(blimp.token_count_control(tokenizer, pairs)))
        control.write_text(json.dumps(rows) + "\n")


def analyze():
    import numpy as np

    from information_guided_bpe.survey import blimp, noinferioridad

    scope = read(final_evaluation.CONFIG_PATH)["analyses"]
    blimp_config = read("configs/blimp_eval_v1.json")
    pairs = blimp.load_pairs(ROOT / blimp_config["dataset"]["root"], **blimp_config["loader_options"])
    config, task, raw, families, extra = reversal_sets()
    folder = OUTPUT / "capabilities"
    rows = {(r["rule"], r["seed"]): r for r in (json.loads(p.read_text()) for p in sorted(folder.glob("*_s*.json")))}
    if set(rows) != {(rule, seed) for rule in RULES for seed in SEEDS}:
        raise ValueError("Faltan modelos en la evaluación de capacidades")
    if len({r["reversal"]["task"]["receipt"]["batch_order_sha256"] for r in rows.values() if r["seed"] == 0}) != 1:
        raise AssertionError("BPE e información no vieron los mismos ejemplos en el mismo orden")

    def matrix(rule, getter):
        return np.array([getter(rows[rule, seed]) for seed in SEEDS], dtype=np.float64)

    b = scope["blimp"]["bootstrap"]
    blimp_result = noinferioridad.noninferiority_difference(
        matrix("information", lambda r: r["blimp"]["correct"]), matrix("bpe", lambda r: r["blimp"]["correct"]),
        margin_pp=blimp_config["inference"]["margin_pp"], replicates=b["replicates"], confidence=b["confidence"],
        seed=b["seed"], clusters=[p["uid"] for p in pairs])
    blimp_result["per_run"] = {f"{rule}_s{seed}": {k: v for k, v in rows[rule, seed]["blimp"]["summary"].items()}
                               for rule in RULES for seed in SEEDS}
    blimp_result["token_count_control"] = json.loads((folder / "token_count_control.json").read_text())
    blimp_result["excluded_pairs_by_context"] = 0

    r = scope["reversal"]["bootstrap"]
    chance = float(np.mean([len(config["primary_task"]["alphabet"]) ** -len(s) for s in raw["dev"]]))
    gate = [noinferioridad.beats_chance(rows["bpe", seed]["reversal"]["task"]["scores"]["dev"]["correct"], chance,
                                        margin=config["chance"]["clearly_above_chance_margin"],
                                        control_correct=rows["bpe", seed]["reversal"]["shuffled_control"]["scores"]["dev"]["correct"])
            for seed in SEEDS]
    reversal_result = {"chance_gate": {"per_seed": gate, "passed": all(g["beats_chance"] for g in gate),
                                       "analytic_dev_chance": chance}}
    reversal_result["test"] = noinferioridad.noninferiority_difference(
        matrix("information", lambda x: x["reversal"]["task"]["scores"]["test"]["correct"]),
        matrix("bpe", lambda x: x["reversal"]["task"]["scores"]["test"]["correct"]),
        margin_pp=config["inference"]["margin_pp"], replicates=r["replicates"], confidence=r["confidence"],
        seed=r["seed"], clusters=families["test"])
    if not reversal_result["chance_gate"]["passed"]:
        reversal_result["test"]["interpretation"] = "BPE no superó el control de azar en desarrollo: no se interpreta la no inferioridad"
    reversal_result["exploratory"] = {
        split: {f"{rule}_s{seed}": rows[rule, seed]["reversal"]["task"]["scores"][split]["exact_match"]
                for rule in RULES for seed in SEEDS} for split in extra}
    reversal_result["per_run"] = {f"{rule}_s{seed}": {split: rows[rule, seed]["reversal"]["task"]["scores"][split]["exact_match"]
                                                      for split in ("dev", "test")}
                                  for rule in RULES for seed in SEEDS}
    seconds = sum(x["blimp"]["seconds"] + sum(v["seconds"] for v in x["reversal"].values()) for x in rows.values())
    return {"blimp": blimp_result, "reversal": reversal_result, "gpu_seconds_recorded": seconds,
            "model_sha256": {f"{rule}_s{seed}": rows[rule, seed]["model_sha256"] for rule in RULES for seed in SEEDS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--execute", action="store_true")
    stage.add_argument("--analyze", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not (ROOT / final_evaluation.OPENING_PATH).exists():
        raise PermissionError("Las capacidades finales se evalúan después de registrar la apertura")
    if args.execute:
        plan = final_evaluation.verified_checkpoints(args.artifacts, read("configs/scale_main_v1.json"),
                                                     read("docs/datos/main_development_v1_results.json"))
        execute(plan, args.device)
        return
    output = OUTPUT / "capabilities.json"
    if output.exists():
        raise FileExistsError("Ya existe el resultado de capacidades")
    payload = json.dumps(analyze(), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    print(output)


if __name__ == "__main__":
    main()
