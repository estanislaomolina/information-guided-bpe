"""Referencias lentas de las seis reglas, para cualquier pretokenización.

Cada paso recalcula todo desde el corpus (como `BPE._train_corpus`), de modo que
sirven para comprobar `survey.engine` y no para entrenar a escala. Se apoyan en
el motor común `BPE._train_corpus` y en los helpers de las clases de
referencia (`candidate_statistics`, `choose_information_pair`,
`cohesion_statistics`, `cohesion_gain`); solo la dispersión es nueva y se
calcula con `fractions.Fraction` y la definición directa de DP, de forma
independiente de la reescritura algebraica del motor.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import random

from ..bpe import BPE, _merge
from ..bpe_a import BPEA, count_effective_pairs
from ..bpe_cohesion import cohesion_gain, cohesion_statistics
from ..bpe_information import candidate_statistics, choose_information_pair
from .engine import ALPHA_RULES, RULES, dispersion_scale
from .pretokenization import check_scheme, pretokenize
from .tokenizers import SurveyBPE


def _effective_savings(corpus) -> Counter:
    savings: Counter = Counter()
    for tokens, weight in corpus.items():
        for pair, saved in count_effective_pairs(tokens).items():
            savings[pair] += saved * weight
    return savings


def train_reference(texts, num_merges, rule="bpe", *, alpha=0.9, seed=17, type_means=None,
                    pretokenization="whitespace", groups=None, cohesion_signal=None) -> SurveyBPE:
    if rule not in RULES:
        raise ValueError(f"Regla desconocida: {rule}")
    scheme = check_scheme(pretokenization)
    texts = list(texts)
    corpus = Counter(tuple(part) for text in texts for part in pretokenize(text, scheme))
    trace: list[dict] = []
    if rule == "bpe":
        fitted = BPE._train_corpus(corpus, num_merges)
    elif rule == "bpe_a":
        fitted = BPEA._train_corpus(corpus, num_merges)
    elif rule == "random":
        generator = random.Random(seed)

        def selector(counts, current, vocabulary):
            savings = _effective_savings(current)
            maximum = max(savings.values())
            return generator.choice(sorted(pair for pair in counts if savings[pair] >= alpha * maximum))

        fitted = BPE._train_corpus(corpus, num_merges, selector)
    elif rule == "information":
        cache: dict = {}

        def selector(counts, current, vocabulary):
            n, s1, s2, savings, products = candidate_statistics(current, vocabulary, type_means, cache)
            return choose_information_pair(n, s2, savings, products, alpha)

        fitted = BPE._train_corpus(corpus, num_merges, selector)
    elif rule == "cohesion":
        gains: dict = {}

        def selector(counts, current, vocabulary):
            savings, folds = cohesion_statistics(current, vocabulary, cohesion_signal)
            maximum = max(savings.values())
            candidates = sorted(pair for pair, saved in savings.items() if saved >= alpha * maximum)
            scores = {}
            for pair in candidates:
                pieces = (vocabulary[pair[0]], vocabulary[pair[1]])
                terms = []
                for fold in (0, 1):
                    count = folds[fold][pair]
                    if count:
                        key = (fold, *pieces)
                        if key not in gains:
                            gains[key] = cohesion_gain(cohesion_signal.models[1 - fold], *pieces)
                        terms.append(count * gains[key])
                scores[pair] = math.fsum(terms) / savings[pair]
            pair = min(candidates, key=lambda c: (-scores[c], -savings[c], c))
            trace.append({"pair": pair, "saved": savings[pair], "a_max": maximum, "admissible": len(candidates),
                          "gain_bits_per_byte": scores[pair], "fold_savings": [folds[i][pair] for i in (0, 1)]})
            return pair

        fitted = BPE._train_corpus(corpus, num_merges, selector)
    else:
        groups = list(range(len(texts))) if groups is None else list(groups)
        if len(groups) != len(texts):
            raise ValueError("Se requiere un grupo por texto")
        group_bytes: Counter = Counter()
        by_group: Counter = Counter()  # (ids, grupo) -> ocurrencias del tipo en ese grupo
        for text, group in zip(texts, groups):
            group_bytes[group] += len(text.encode("utf-8"))
            for part in pretokenize(text, scheme):
                by_group[(tuple(part), group)] += 1
        total_bytes, min_share = dispersion_scale(group_bytes)
        state = {"types": by_group, "last": None}

        def selector(counts, current, vocabulary):
            if state["last"] is not None:
                pair, new_id = state["last"]
                merged: Counter = Counter()
                for (ids, group), count in state["types"].items():
                    merged[(_merge(ids, pair, new_id), group)] += count
                state["types"] = merged
            per_group: dict = {}
            for (ids, group), count in state["types"].items():
                for candidate, saved in count_effective_pairs(ids).items():
                    per_group.setdefault(candidate, Counter())[group] += saved * count
            savings = {candidate: sum(v.values()) for candidate, v in per_group.items()}
            if savings != dict(_effective_savings(current)):
                raise AssertionError("El estado por grupo no coincide con el corpus")
            maximum = max(savings.values())
            scored = {}
            for candidate, saved in savings.items():
                if saved < alpha * maximum:
                    continue
                # DP = 1/2 Σ_g |v_g/V − b_g/B| sobre TODOS los grupos, en fracciones exactas.
                scored[candidate] = Fraction(1, 2) * sum(
                    abs(Fraction(per_group[candidate].get(group, 0), saved) - Fraction(bytes_, total_bytes))
                    for group, bytes_ in group_bytes.items())
            pair = min(scored, key=lambda c: (scored[c], c))
            dp = float(scored[pair])
            trace.append({"pair": pair, "saved": savings[pair], "a_max": maximum, "admissible": len(scored),
                          "dp": dp, "dp_normalized": dp / (1 - min_share),
                          "groups_with_pair": len(per_group[pair])})
            state["last"] = (pair, len(vocabulary))
            return pair

        fitted = BPE._train_corpus(corpus, num_merges, selector)
    return SurveyBPE(fitted.vocabulary, fitted.steps, pretokenization=scheme, rule=rule,
                     alpha=alpha if rule in ALPHA_RULES else None, seed=seed if rule == "random" else None,
                     trace=tuple(trace))
