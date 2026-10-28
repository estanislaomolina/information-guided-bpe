"""Ensayo integral diminuto: la selección termina antes de abrir la reserva."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from information_guided_bpe.corpora import sha256
from information_guided_bpe.iteration import run_iteration
from information_guided_bpe.iteration_data import read_split
from information_guided_bpe.iteration_analysis import audit_segmentations, audit_selected_types, collect_iteration


class ImmediatePool:
    """Ejecutar las mismas fases sin procesos para instrumentar sus lecturas."""
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, function, jobs):
        return map(function, jobs)


class IterationPipeline(unittest.TestCase):
    def test_selection_is_frozen_before_reserved_text_is_read_and_resume_does_not_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((Path(__file__).resolve().parents[1] / "configs/iteration_v2.json").read_text())
            config.update(experiment="tiny", corpora=["Books"], languages=["en"], orders=[1, 2],
                          alphas=[0.8, 1.0], vocabulary_size=258, tokens_per_byte_cap=99, threads=1)
            config["model"] = {"context": 4, "layers": 1, "heads": 1, "width": 8}
            config["training"].update(epochs=1, batch_size=2, evaluations=1, comparison_flops=1000)
            config["confirmation_seeds"] = [0, 1]
            directory = root / "data/opus_books/tiny"
            directory.mkdir(parents=True)
            documents = {"train": [("a", "aaaaa bc bc"), ("b", "bc bc bc café")],
                         "signal_dev": [("c", "aaaa bc")], "model_dev": [("d", "bc aaaaa")],
                         "confirmation": [("e", "café aaaa bc")]}
            manifest = {"corpus": "Books", "config": {}, "previous_exposed_groups": [], "splits": {}}
            for split, rows in documents.items():
                path = directory / f"{split}.jsonl"
                path.write_text("".join(json.dumps({"group": group, "texts": {"en": text}}) + "\n" for group, text in rows))
                manifest["splits"][split] = {"sha256": sha256(path), "bytes": {"en": sum(len(t.encode()) for _, t in rows)},
                                             "groups": [group for group, _ in rows],
                                             "original_groups": [group for group, _ in rows]}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            reads = []

            def guarded_read(base, metadata, split, **kwargs):
                if split == "confirmation":
                    frozen = root / "outputs/tiny/freeze.json"
                    self.assertTrue(frozen.exists())
                    selected = json.loads(frozen.read_text())["conditions"][0]
                    self.assertIn(selected["winner"]["name"], selected["shortlist"])
                    self.assertNotIn("confirmation_bpb", selected)
                reads.append(split)
                return read_split(base, metadata, split, **kwargs)

            with patch("information_guided_bpe.iteration.prepare_iteration", return_value=(directory, manifest)), \
                 patch("information_guided_bpe.iteration.ProcessPoolExecutor", ImmediatePool), \
                 patch("information_guided_bpe.iteration.read_split", side_effect=guarded_read):
                run_iteration(root, config)
                self.assertEqual(reads.count("confirmation"), 1)
                result = json.loads((root / "outputs/tiny/results.json").read_text())
                self.assertEqual(len(result["confirmation"][0]["pairs"]), 2)
                count = len(reads)
                run_iteration(root, config)
                self.assertEqual(len(reads), count)
            report = collect_iteration(root, "tiny")
            self.assertTrue(report["complete"])
            self.assertEqual(len(report["summary"]), 1)

            def train_only_read(base, metadata, split, **kwargs):
                self.assertEqual(split, "train", "La auditoría posterior no debe abrir la reserva")
                return read_split(base, metadata, split, **kwargs)

            with patch("information_guided_bpe.iteration_data.read_split", side_effect=train_only_read):
                audit = audit_selected_types(root, "tiny")
            self.assertEqual(len(audit["rows"]), 2)
            self.assertEqual(audit, audit_selected_types(root, "tiny"))
            def no_reserved_read(base, metadata, split, **kwargs):
                self.assertIn(split, {"train", "signal_dev", "model_dev"})
                return read_split(base, metadata, split, **kwargs)
            with patch("information_guided_bpe.iteration_data.read_split", side_effect=no_reserved_read):
                segmentation = audit_segmentations(root, "tiny")
            self.assertEqual(len(segmentation["rows"]), 1)
            self.assertEqual(segmentation, audit_segmentations(root, "tiny"))


if __name__ == "__main__":
    unittest.main()
