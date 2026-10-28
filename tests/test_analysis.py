"""Controles que impiden presentar pares incompatibles como comparación válida."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from information_guided_bpe.analysis import aggregate_comparisons, paired_comparisons


def run(rule, loss):
    return {"corpus": "Books", "config": {}, "language": "en", "seed": 0, "tokenizer": rule,
            "model": {"context": 8}, "parameters": 10, "initial_parameters_sha256": "same",
            "training": {"byte_budget": 100, "comparison_flops": 20}, "device": "cpu", "threads": 1,
            "signal": {"seed": 17}, "data": {"splits": {"train": {"sha256": "train"}, "validation": {"sha256": "validation"}}},
            "information_metrics": {"validation_occurrence": {"s1": 100, "cv": 0.5}},
            "tokens_per_byte": {"validation": 0.5},
            "history": [{"train_bytes": 100, "val_bytes": 20, "val_bpb": loss, "val_loss_cv": 0.5,
                         "train_flops": 20, "compute_comparison": True}]}


class AnalysisProperties(unittest.TestCase):
    def test_paired_ratio_is_within_language_and_missing_pairs_are_explicit(self):
        a, b = run("bpe", 2), run("information", 1.8)
        spanish = deepcopy(a)
        spanish.update(language="es")
        pairs, pending = paired_comparisons([a, b, spanish])
        self.assertEqual(pending, [("Books", "es", 0)])
        self.assertAlmostEqual(pairs[0]["bpb_ratio"], 0.9)
        aggregate = aggregate_comparisons(pairs)[0]
        self.assertEqual(aggregate["information_wins"], 1)
        self.assertIsNone(aggregate["paired_difference_sd"])

    def test_mismatched_data_exposure_initialization_or_signal_is_rejected(self):
        a = run("bpe", 2)
        changes = [
            lambda b: b["data"]["splits"]["train"].update(sha256="different"),
            lambda b: b["history"][0].update(train_bytes=99),
            lambda b: b.update(initial_parameters_sha256="different"),
            lambda b: b.update(signal={"seed": 99}),
            lambda b: b["information_metrics"]["validation_occurrence"].update(s1=101),
        ]
        for change in changes:
            b = run("information", 1.8)
            change(b)
            with self.assertRaises(ValueError):
                paired_comparisons([a, b])


if __name__ == "__main__":
    unittest.main()
