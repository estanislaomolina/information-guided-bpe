"""Protecciones contra fuga de datos y selección por resultados de reserva."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from information_guided_bpe.bpe_random import BPERandom
from information_guided_bpe.corpora import sha256
from information_guided_bpe.iteration import shortlist_candidates
from information_guided_bpe.iteration_data import connected_records, read_split, split_iteration


class IterationProperties(unittest.TestCase):
    def records(self):
        return [
            {"id": "a", "group": "A", "texts": {"en": "shared passage", "es": "uno"}},
            {"id": "b", "group": "B", "texts": {"en": "SHARED passage", "es": "dos"}},
            {"id": "b2", "group": "B", "texts": {"en": "unique B", "es": "tres"}},
            *[{"id": g, "group": g, "texts": {"en": g, "es": g + " es"}} for g in "CDE"],
        ]

    def test_reserve_excludes_exposed_components_and_preserves_crossfit_group(self):
        config = {"split_seed": 73, "Books": {"confirmation_groups": 1, "signal_dev_groups": 1, "model_dev_groups": 1}}
        splits = split_iteration(self.records(), {"A", "C", "E"}, config, "Books")
        self.assertEqual({r["original_group"] for r in splits["confirmation"]}, {"D"})
        all_groups = [{r["group"] for r in rows} for rows in splits.values()]
        for index, groups in enumerate(all_groups):
            self.assertTrue(all(not groups & other for other in all_groups[index + 1:]))
        connected = connected_records(self.records())
        self.assertEqual(next(r["group"] for r in connected if r["id"] == "a"),
                         next(r["group"] for r in connected if r["id"] == "b2"))
        with self.assertRaises(ValueError):
            split_iteration(self.records(), set("ABCDE"), config, "Books")

    def test_confirmation_requires_matching_frozen_data_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            path = directory / "confirmation.jsonl"
            path.write_text(json.dumps({"id": "reserved"}) + "\n")
            digest = sha256(path)
            manifest = {"corpus": "Books", "splits": {"confirmation": {"sha256": digest}}}
            with self.assertRaises(ValueError):
                read_split(directory, manifest, "confirmation")
            freeze = directory / "freeze.json"
            freeze.write_text(json.dumps({"data_hashes": {"Books": {"confirmation": "wrong"}}}))
            with self.assertRaises(ValueError):
                read_split(directory, manifest, "confirmation", frozen_selection=freeze)
            freeze.write_text(json.dumps({"data_hashes": {"Books": {"confirmation": digest}}}))
            self.assertEqual(read_split(directory, manifest, "confirmation", frozen_selection=freeze), [{"id": "reserved"}])
            path.write_text('{"id":"changed"}\n')
            with self.assertRaises(ValueError):
                read_split(directory, manifest, "confirmation", frozen_selection=freeze)

    def test_exposure_survives_removing_a_group_that_contains_only_exact_copies(self):
        records = [{"id": "a", "group": "A", "texts": {"en": "same", "es": "igual"}},
                   {"id": "b", "group": "B", "texts": {"en": "same", "es": "igual"}},
                   *[{"id": g, "group": g, "texts": {"en": g, "es": g}} for g in "CDEF"]]
        connected = connected_records(records)
        self.assertFalse(any(r["original_group"] == "B" for r in connected))
        self.assertEqual(next(r["related_original_groups"] for r in connected if r["group"] == "A"), ["A", "B"])
        config = {"split_seed": 73, "Books": {"confirmation_groups": 1, "signal_dev_groups": 1, "model_dev_groups": 1}}
        splits = split_iteration(records, {"B", "C", "D", "E"}, config, "Books")
        self.assertEqual({r["original_group"] for r in splits["confirmation"]}, {"F"})

    def test_shortlist_uses_only_signal_development_and_compression_gate(self):
        candidates = [
            {"name": "bad_length", "alpha": 0.8, "tokens_per_byte_ratio": 1.04, "information_cv": 0.1},
            {"name": "good_cv", "alpha": 0.9, "tokens_per_byte_ratio": 1.01, "information_cv": 0.2},
            {"name": "good_length", "alpha": 1.0, "tokens_per_byte_ratio": 1.0, "information_cv": 0.3},
        ]
        result = shortlist_candidates(candidates, 2, 1.03)
        self.assertEqual([r["name"] for r in result], ["good_cv", "good_length"])
        with self.assertRaises(ValueError):
            shortlist_candidates(candidates[:1], 2, 1.03)

    def test_random_control_is_deterministic_reversible_and_respects_savings_filter(self):
        texts = ["aaaaa", "bc bc bc", "café 🧉"]
        tokenizer = BPERandom.train(texts, 12, alpha=1, seed=17)
        self.assertEqual(tokenizer, BPERandom.train(texts, 12, alpha=1, seed=17))
        self.assertEqual(tokenizer.steps[0].pair, (ord("b"), ord("c")))
        for text in texts + ["中文\n  é", ""]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        with self.assertRaises(ValueError):
            BPERandom.train(texts, alpha=0)


if __name__ == "__main__":
    unittest.main()
