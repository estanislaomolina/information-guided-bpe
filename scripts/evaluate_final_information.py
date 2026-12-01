"""H1 sobre la cohorte final: CV de la información por token de cada tokenizador (#18).

La señal es el modelo de evaluación de `crossfit_information` ajustado con la
misma muestra de train que usó #30 (33.554.432 bytes, orden 5, semilla de señal
17, pretokenización gpt2). Se verifica la identidad de esa muestra con el
registro de `docs/datos/tokenizers_main_v1_results.json`. El test no participa
en el ajuste. Corre en CPU después de registrar la apertura y escribe
`outputs/final_evaluation_v1/information_cv.json`.

Los tokenizadores son deterministas, así que no hay semillas de modelo: el
intervalo viene de remuestrear grupos de host/copias y es descriptivo.
"""

import argparse
import json
import math
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.survey import final_evaluation, h2, tokenizers
from information_guided_bpe.survey.information import crossfit_information
from information_guided_bpe.survey.io import document_exposure, read_documents_prefix
from information_guided_bpe.survey.pretokenization import pretokenize

RULES = ("bpe", "information", "bpe_a", "dispersion")


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True,
                        help="Raíz con data/dolma_scale_main_v1/train.jsonl y los tokenizadores finales")
    args = parser.parse_args()
    output = ROOT / "outputs/final_evaluation_v1/information_cv.json"
    if output.exists():
        raise FileExistsError("Ya existe el resultado de H1")
    selection = json.loads((ROOT / "docs/datos/tokenizers_main_v1_results.json").read_text())
    config = json.loads((ROOT / "configs/tokenizers_main_v1.json").read_text())
    started = time.perf_counter()

    train, groups, _ = read_documents_prefix(args.artifacts / config["train"], config["language"],
                                             config["selected_train_max_bytes"])
    expected = selection["final_exposure"]["signal_evaluation_fit"]
    observed = document_exposure(train, groups)
    if any(observed[key] != expected[key] for key in expected):
        raise ValueError("La muestra de train no es la que ajustó la señal en #30")
    signal = crossfit_information(train, groups, order=config["selected_order"], seed=config["signal_seed"],
                                  pretokenization=config["pretokenization"])
    del train, groups
    signal_seconds = time.perf_counter() - started

    documents, test_groups = final_evaluation.load_opened_documents(ROOT)
    loaded = {rule: tokenizers.load_tokenizer(args.artifacts / "outputs/tokenizers_main_selection_v1/final"
                                              / f"{rule}_32768.json") for rule in RULES}
    moments = {rule: np.zeros((len(documents), 3)) for rule in RULES}
    tick = time.perf_counter()
    for d, text in enumerate(documents):
        values = signal.evaluation_model.surprise(text)
        for rule, tokenizer in loaded.items():
            n = total = squared = 0.0
            offset = 0
            for part in pretokenize(text, tokenizer.pretokenization):
                local = 0
                for token in tokenizer.encode_part(part):
                    size = len(tokenizer.vocabulary[token])
                    information = math.fsum(values[offset + local:offset + local + size])
                    n += 1
                    total += information
                    squared += information * information
                    local += size
                offset += len(part)
            if offset != len(values):
                raise AssertionError("La pretokenización no conservó los bytes del documento")
            moments[rule][d] = (n, total, squared)
        if d % 5000 == 0:
            print(f"{d}/{len(documents)} documentos, {time.perf_counter() - tick:.0f} s", flush=True)
    scoring_seconds = time.perf_counter() - tick

    group_ids, inverse = np.unique(np.asarray(test_groups, dtype=str), return_inverse=True)
    grouped = {rule: np.stack([np.bincount(inverse, weights=moments[rule][:, k], minlength=len(group_ids))
                               for k in range(3)], axis=1) for rule in RULES}
    per_rule = {rule: {"tokens": int(m[:, 0].sum()), "information_bits": float(m[:, 1].sum()),
                       "information_cv": float(h2.cv_from_moments(m.sum(axis=0)))} for rule, m in grouped.items()}
    interval = h2.assess_cv_ratio(grouped["information"][None], grouped["bpe"][None],
                                  replicates=10000, confidence=0.95, seed=20261121)
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"split": "final_test", "documents": len(documents), "groups": len(group_ids),
              "signal": {"order": config["selected_order"], "signal_seed": config["signal_seed"],
                         "pretokenization": config["pretokenization"], "train_sample": observed},
              "per_rule": per_rule,
              "ratio_information_bpe": per_rule["information"]["information_cv"] / per_rule["bpe"]["information_cv"],
              "group_bootstrap": interval,
              "scope": "H1 descriptiva: intervalo por grupos sin semillas de modelo",
              "signal_seconds": signal_seconds, "scoring_seconds": scoring_seconds,
              "peak_rss_bytes": int(usage if sys.platform == "darwin" else usage * 1024)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
