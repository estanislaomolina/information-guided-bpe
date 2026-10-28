"""Control aleatorio reproducible dentro del mismo filtro de ahorro."""

from collections import Counter
from dataclasses import dataclass
import math
import random

from .bpe import BPE, pretokenize
from .bpe_a import count_effective_pairs


@dataclass(frozen=True)
class BPERandom(BPE):
    alpha: float = 0.9
    seed: int = 17

    @classmethod
    def train(cls, texts, num_merges=10, *, alpha=0.9, seed=17):
        """Elegir uniformemente entre candidatos admisibles ordenados por IDs.

        La semilla del tokenizador es independiente de la del Transformer.
        Se conserva el motor BPE común y el ahorro sin superposición.
        """
        if isinstance(texts, str):
            raise TypeError("Pasar una colección de textos")
        if num_merges < 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("Fusiones no negativas y alpha en (0,1]")
        corpus = Counter(tuple(part) for text in texts for part in pretokenize(text))
        generator = random.Random(seed)

        def selector(counts, current, vocabulary):
            savings = Counter()
            for tokens, weight in current.items():
                for pair, saved in count_effective_pairs(tokens).items():
                    savings[pair] += saved * weight
            maximum = max(savings.values())
            candidates = sorted(pair for pair in counts if savings[pair] >= alpha * maximum)
            return generator.choice(candidates)

        fitted = BPE._train_corpus(corpus, num_merges, selector)
        return cls(fitted.vocabulary, fitted.steps, alpha, seed)
