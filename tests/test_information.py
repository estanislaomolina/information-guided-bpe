"""Oráculos independientes para la señal y el criterio matemático del survey."""

from collections import Counter
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from information_guided_bpe import BPE, BPEInformation, pretokenize
from information_guided_bpe.bpe_information import candidate_statistics, choose_information_pair
from information_guided_bpe.information import ByteNGram, InformationSignal, audit_type_approximation, crossfit_information, token_information_metrics


class InformationProperties(unittest.TestCase):
    def test_ngram_is_normalized_even_for_unseen_context_and_bytes(self):
        model = ByteNGram(order=3).fit(["aaaa", "ñ"])
        for context in (b"", b"a", b"aa", b"unseen"):
            probabilities = [model.probability(value, context) for value in range(256)]
            self.assertAlmostEqual(math.fsum(probabilities), 1.0, places=12)
            self.assertTrue(all(0 < p < 1 for p in probabilities))
        self.assertEqual(len(model.surprise("🧉")), 4)
        model.fit(["ab", "cd"])
        self.assertNotIn(b"bc", model.counts)

    def test_crossfit_scores_only_with_other_groups_and_weights_occurrences(self):
        texts = ["a a a", "a b", "c a", "d a"]
        groups = ["author_a", "author_a", "author_b", "author_c"]
        signal = crossfit_information(texts, groups)
        fold_groups = signal.metadata["fold_groups"]
        self.assertFalse(set(fold_groups[0]) & set(fold_groups[1]))
        for i, (text, group) in enumerate(zip(texts, groups)):
            fold = next(f for f in (0, 1) if group in fold_groups[f])
            reference = ByteNGram().fit([text for text, g in zip(texts, groups) if g in fold_groups[1 - fold]])
            self.assertEqual(signal.occurrence_scores[i], reference.surprise(text))
        all_a = [score for text, scores in zip(texts, signal.occurrence_scores)
                 for value, score in zip(text.encode(), scores) if value == ord("a")]
        self.assertAlmostEqual(signal.type_means[b"a"][0], math.fsum(all_a) / len(all_a))
        with self.assertRaises(ValueError):
            crossfit_information(["identical", "IDENTICAL"], ["a", "b"])

    def test_survey_toy_selects_information_not_largest_saving(self):
        savings = Counter({(0, 1): 10, (2, 3): 9, (4, 5): 8, (6, 7): 6})
        products = Counter({(0, 1): 120, (2, 3): 35, (4, 5): 30, (6, 7): 10})
        self.assertEqual(choose_information_pair(100, 5000, savings, products, 0.8), (2, 3))
        self.assertEqual(choose_information_pair(100, 5000, savings, products, 1.0), (0, 1))

    def test_candidate_formula_matches_brute_force_on_overlapping_occurrences(self):
        vocabulary = [bytes([i]) for i in range(256)]
        corpus = Counter({tuple(b"aaaa"): 3, tuple(b"ababa"): 2})
        means = {b"aaaa": (1, 3, 2, 7), b"ababa": (2, 5, 1, 9, 4)}
        n, s1, s2, savings, products = candidate_statistics(corpus, vocabulary, means)
        cache = {}
        self.assertEqual((n, s1, s2, savings, products), candidate_statistics(corpus, vocabulary, means, cache))
        # Cambiar frecuencias no debe reutilizar contribuciones ya ponderadas.
        doubled = Counter({tokens: 2 * weight for tokens, weight in corpus.items()})
        self.assertEqual(candidate_statistics(doubled, vocabulary, means),
                         candidate_statistics(doubled, vocabulary, means, cache))
        for candidate in savings:
            direct_n = 0
            direct_s1 = direct_s2 = 0.0
            for tokens, frequency in corpus.items():
                values = means[bytes(tokens)]
                output = []
                position = 0
                while position < len(tokens):
                    if tokens[position:position + 2] == candidate:
                        output.append(values[position] + values[position + 1])
                        position += 2
                    else:
                        output.append(values[position])
                        position += 1
                direct_n += len(output) * frequency
                direct_s1 += sum(output) * frequency
                direct_s2 += sum(value ** 2 for value in output) * frequency
            self.assertEqual(n - savings[candidate], direct_n)
            self.assertEqual(s1, direct_s1)
            self.assertEqual(s2 + 2 * products[candidate], direct_s2)
        self.assertEqual(savings[(97, 97)], 6)

    def test_encoding_reversibility_determinism_and_trace_invariants(self):
        texts = ["aaaa café 🧉", "bc bc bc", "mañana aaa"]
        signal = crossfit_information(texts, ["a", "b", "c"])
        tokenizer = BPEInformation.train(texts, 12, signal=signal, alpha=0.9)
        repeated = BPEInformation.train(texts, 12, signal=signal, alpha=0.9)
        self.assertEqual(tokenizer, repeated)
        self.assertIs(BPEInformation.encode_part, BPE.encode_part)
        for text in texts + ["中文\t\n", "", "é café"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        for step, trace in zip(tokenizer.steps, tokenizer.information_steps):
            self.assertEqual(step.tokens_saved, trace["saved"])
            self.assertGreaterEqual(trace["saved"], 0.9 * trace["a_max"])
            self.assertAlmostEqual(trace["s1"], tokenizer.information_steps[0]["s1"])
            self.assertEqual(trace["n_after"], step.tokens_after)
        for before, after in zip(tokenizer.information_steps, tokenizer.information_steps[1:]):
            self.assertAlmostEqual(before["s2_after"], after["s2_before"])
        exact = token_information_metrics(tokenizer, texts, occurrence_scores=signal.occurrence_scores)
        approx = token_information_metrics(tokenizer, texts, type_means=signal.type_means)
        self.assertAlmostEqual(exact["s1"], approx["s1"])
        self.assertAlmostEqual(approx["cv"], tokenizer.information_steps[-1]["cv_after"])
        reference = token_information_metrics(BPE.train(texts, 12), texts, occurrence_scores=signal.occurrence_scores)
        self.assertAlmostEqual(exact["s1"], reference["s1"])
        for piece in tokenizer.vocabulary[256:]:
            self.assertEqual(len(pretokenize(piece.decode("utf-8", errors="replace"))), 1)

    def test_invalid_signal_and_alpha_are_rejected(self):
        for settings in ({"mass": float("nan")}, {"unigram_smoothing": float("inf")}, {"order": 1.5}):
            with self.assertRaises(ValueError):
                ByteNGram(**settings)
        for alpha in (0, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                BPEInformation.train(["ab", "cd"], alpha=alpha)
        signal = InformationSignal({b"ab": (1, float("nan"))}, [], None, {})
        with self.assertRaises(ValueError):
            BPEInformation.train(["ab"], signal=signal)

    def test_product_audit_is_exact_when_information_has_no_context_variation(self):
        texts = ["aaaa", "abab"]
        means = {b"aaaa": (1, 2, 3, 4), b"abab": (5, 6, 7, 8)}
        signal = InformationSignal(means, [means[text.encode()] for text in texts], None, {})
        tokenizer = BPEInformation.train(texts, 3, signal=signal)
        audit = audit_type_approximation(tokenizer, texts, signal)
        for row in audit["rows"]:
            self.assertEqual(row["p_exact"], row["p_type_mean"])
            self.assertEqual(row["relative_error"], 0)


if __name__ == "__main__":
    unittest.main()
