"""Propiedades que evitan comparaciones sesgadas o métricas mal normalizadas."""

import math
import io
import gzip
from pathlib import Path
import sys
import unittest
import zipfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from information_guided_bpe import BPE, BPEA
from information_guided_bpe.corpora import _sentences, grouped_split, read_parallel_globalvoices, select_parallel
from information_guided_bpe.lm import GPT, GPTConfig, TrainConfig, encode_documents, evaluate, stream_batches, token_byte_lengths, train


class CorpusProperties(unittest.TestCase):
    def test_news_keeps_translations_and_same_month_related_before_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            refs = [f"2020_{month:02d}_01_article-{i}.xml" for i, month in enumerate((1, 1, 2, 3, 4))]
            alignment = '<cesAlign>' + ''.join(
                f'<linkGrp fromDoc="en/{ref}.gz" toDoc="es/{ref}.gz"><link xtargets="1;1"/></linkGrp>'
                for ref in refs) + '</cesAlign>'
            with gzip.open(directory / "en-es.xml.gz", "wt") as out:
                out.write(alignment)
            for lang in ("en", "es"):
                with zipfile.ZipFile(directory / f"{lang}.zip", "w") as archive:
                    for i, ref in enumerate(refs):
                        text = f"{lang} article {i} " + "long unique story " * 12
                        xml = '<text><head><w>Metadata</w></head><s id="1"><chunk><w>' + text + '</w></chunk></s></text>'
                        archive.writestr(f"GlobalVoices/xml/{lang}/{ref}", "" if i == 4 and lang == "en" else xml)
            diagnostics = {}
            records = read_parallel_globalvoices(directory, {"seed": 17, "max_articles": 5, "links_per_fragment": 16}, diagnostics)
            self.assertEqual(len(records), 4)
            self.assertEqual(len(diagnostics["unreadable_article_pairs"]), 1)
            self.assertEqual(records[0]["group"], records[1]["group"])
            self.assertEqual(set(records[0]["source_documents"]), {"en", "es"})
            splits = grouped_split(records, 17, 1)
            membership = {r["id"]: split for split, rows in splits.items() for r in rows}
            self.assertEqual(membership[records[0]["id"]], membership[records[1]["id"]])

    def test_xml_preserves_words_inside_nested_syntactic_chunks(self):
        # OPUS anida palabras en chunks ingleses; omitirlas dejaría puntuación.
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("Books/xml/en/example.xml", '<text><head><s id="meta"><w>Metadata</w></s></head><body><s id="s1"><chunk><w>The</w><w>cat</w></chunk><w>.</w></s></body></text>')
        with zipfile.ZipFile(buffer) as archive:
            self.assertEqual(_sentences(archive, "en/example.xml.gz"), {"s1": "The cat ."})

    def test_related_authors_and_duplicate_translations_stay_together(self):
        records = [
            {"id": "a1", "group": "A", "texts": {"en": "Same passage", "es": "Uno"}},
            {"id": "a2", "group": "A", "texts": {"en": "Another volume", "es": "Dos"}},
            {"id": "b1", "group": "B", "texts": {"en": " same   PASSAGE ", "es": "Tres"}},
            {"id": "c1", "group": "C", "texts": {"en": "Independent work", "es": "Cuatro"}},
            {"id": "d1", "group": "D", "texts": {"en": "Fourth work", "es": "Cinco"}},
        ]
        splits = grouped_split(records, seed=3, validation_groups=1)
        membership = {r["id"]: split for split, rows in splits.items() for r in rows}
        self.assertEqual(membership["a1"], membership["a2"])
        self.assertEqual(membership["a1"], membership["b1"])
        self.assertEqual(splits, grouped_split(records, 3, 1))
        self.assertFalse({r["group"] for r in splits["train"]} & {r["group"] for r in splits["validation"]})

    def test_parallel_selection_preserves_ids_and_multibyte_budget(self):
        records = [{"id": str(i), "texts": {"en": "a" * 7, "es": "ñ" * 5}} for i in range(20)]
        selected = select_parallel(records, 31, 9)
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected, select_parallel(records, 31, 9))
        for lang in ("en", "es"):
            self.assertLessEqual(sum(len(r["texts"][lang].encode("utf-8")) for r in selected), 31)


class LanguageModelProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_targets_exactly_once_including_short_tail(self):
        # Los números son objetivos únicos para detectar repeticiones u omisiones.
        bos = 99
        stream = np.array([bos, 1, 2, 3, bos, 4, 5, 6, 7, 8], dtype=np.int64)
        for context in (1, 4, 20):
            for batch_size in (1, 3):
                targets = [int(y) for _, batch in stream_batches(stream, context, batch_size, bos)
                           for y in batch.flatten() if y != bos]
                self.assertEqual(targets, list(range(1, 9)))

    def test_uniform_predictions_have_analytic_bpb_on_entire_text(self):
        texts = ["é 🧉", "último fragmento"]
        tokenizer = BPE.train(texts, num_merges=2)
        lengths = token_byte_lengths(tokenizer)
        stream = encode_documents(tokenizer, texts)
        model = GPT(GPTConfig(len(lengths), context=64, layers=1, heads=1, width=8))
        for parameter in model.parameters():
            parameter.data.zero_()
        result = evaluate(model, stream, lengths)
        tokens = int((stream != len(lengths) - 1).sum())
        total_bytes = sum(len(text.encode("utf-8")) for text in texts)
        expected = tokens * math.log2(len(lengths)) / total_bytes
        self.assertEqual(result["bytes"], total_bytes)
        self.assertEqual(result["tokens"], tokens)
        self.assertAlmostEqual(result["bpb"], expected, places=5)
        self.assertTrue(model.training)

    def test_two_tokenizers_expose_exactly_same_bytes_and_are_repeatable(self):
        texts = ["aaaaa", "bc bc bc", "café 🧉"]
        total_bytes = sum(len(text.encode("utf-8")) for text in texts)
        first_pairs = []
        for cls in (BPE, BPEA):
            tokenizer = cls.train(texts, num_merges=2)
            first_pairs.append(tokenizer.steps[0].pair)
            stream = encode_documents(tokenizer, texts)
            lengths = token_byte_lengths(tokenizer)
            states = []
            for _ in range(2):
                torch.manual_seed(4)
                model = GPT(GPTConfig(len(lengths), context=8, layers=1, heads=1, width=8))
                history = train(model, stream, stream, lengths,
                                TrainConfig(total_bytes * 2, batch_size=2, evaluations=2, sampling="sequential_epochs"))
                self.assertEqual(history[-1]["train_bytes"], total_bytes * 2)
                self.assertEqual(history[-1]["train_tokens"], 2 * (stream != len(lengths) - 1).sum())
                self.assertEqual(history[-1]["val_bytes"], total_bytes)
                states.append({k: v.clone() for k, v in model.state_dict().items()})
            self.assertTrue(all(torch.equal(states[0][key], states[1][key]) for key in states[0]))
        self.assertNotEqual(first_pairs[0], first_pairs[1])

    def test_invalid_budget_and_empty_evaluation_fail_clearly(self):
        tokenizer = BPE.train(["abc"])
        lengths = token_byte_lengths(tokenizer)
        stream = encode_documents(tokenizer, ["abc"])
        model = GPT(GPTConfig(len(lengths), context=8, layers=1, heads=1, width=8))
        with self.assertRaises(ValueError):
            train(model, stream, stream, lengths, TrainConfig(2, sampling="sequential_epochs"))
        with self.assertRaises(ValueError):
            evaluate(model, np.array([len(lengths) - 1]), lengths)

    def test_compute_checkpoint_does_not_change_exact_byte_exposure(self):
        texts = ["abcdef ghi", "jkl mno"]
        tokenizer = BPE.train(texts, 2)
        lengths = token_byte_lengths(tokenizer)
        stream = encode_documents(tokenizer, texts)
        model = GPT(GPTConfig(len(lengths), context=4, layers=1, heads=1, width=8))
        target = model.train_flops_per_token() * 9
        history = train(model, stream, stream, lengths, TrainConfig(
            sum(len(t.encode()) for t in texts) * 2, batch_size=2, evaluations=2,
            sampling="sequential_epochs", comparison_flops=target))
        checkpoint = [row for row in history if row["compute_comparison"]]
        self.assertEqual(len(checkpoint), 1)
        self.assertGreaterEqual(checkpoint[0]["train_flops"], target)
        self.assertLess(checkpoint[0]["train_flops"] - target, model.train_flops_per_token() * 8)
        self.assertEqual(history[-1]["train_bytes"], sum(len(t.encode()) for t in texts) * 2)


if __name__ == "__main__":
    unittest.main()
