"""Motor incremental con las seis reglas del piloto del survey.

Extiende `incremental.train_incremental` (BPE, BPE-A, información, aleatoria)
con las reglas que le faltaban para llegar a 16K/32K y con la elección del
esquema de pretokenización. No modifica `incremental.py`: reutiliza su montículo
y su fusión con información, y mantiene las mismas decisiones, desempates y
codificación. Las coincidencias con las referencias lentas se comprueban en el
notebook 15 (`survey.reference`).

Reglas nuevas, ambas dentro del filtro de ahorro Cα = {A(c) >= α·Amax}:

dispersion
    Baseline del survey (Gries, 2008): entre los admisibles, el par más repartido
    entre grupos de documentos, es decir, el de menor DP = ½ Σ_g |v_g/V − b_g/B|.
    v_g son las ocurrencias fusionables (sin superposición) del par en el grupo
    g, V = Σ v_g = A(c), b_g los bytes del grupo y B = Σ b_g. Los b_g no
    dependen de la segmentación. Se compara con aritmética entera exacta:
    Σ_g |v_g·B − b_g·V| = B·V + Σ_{g con v_g>0} (|v_g·B − b_g·V| − b_g·V), de
    modo que solo se recorren los grupos donde aparece el par, y
    DP = N/(2·V·B). Desempate: menor par de IDs. Con un grupo por documento
    (valor por defecto) es la dispersión entre documentos, pero cuesta memoria
    proporcional a documentos × tipos: en corpus grandes pasar `groups`.

cohesion
    Ablación del notebook 10: mayor ganancia media de predecir el fragmento
    derecho dado el izquierdo, usando el n-grama de la otra mitad (señal de
    `survey.cohesion.crossfit_cohesion`). La ganancia depende solo de los bytes
    del par, por lo que se calcula una vez por par y se guarda en caché. Desempates: mayor
    ahorro y luego menor par de IDs.

Complejidad. Como en la referencia incremental, cada fusión solo reescribe los tipos que
contienen el par. Dispersión añade un diccionario grupo→ahorro por par;
cohesión, dos contadores por par. Las reglas ya existentes no pagan nada extra.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Iterable

from ..bpe import MergeStep, Pair
from ..bpe_cohesion import CohesionSignal, cohesion_gain
from ..incremental import _MaxHeap, _merge_with_information
from .pretokenization import check_scheme, pretokenize
from .tokenizers import SurveyBPE

RULES = ("bpe", "bpe_a", "information", "random", "dispersion", "cohesion")
ALPHA_RULES = ("information", "random", "dispersion", "cohesion")


def dispersion_scale(group_bytes: dict) -> tuple[int, float]:
    """B y la cuota mínima de grupo, para normalizar DP en [0, 1]."""
    total = sum(group_bytes.values())
    shares = [b / total for b in group_bytes.values() if b > 0]
    if len(shares) < 2:
        raise ValueError("La dispersión requiere al menos dos grupos con bytes")
    return total, min(shares)


def train_incremental(texts: Iterable[str], num_merges: int, rule: str = "bpe", *,
                      alpha: float = 0.9, seed: int = 17,
                      type_means: dict[bytes, tuple[float, ...]] | None = None,
                      pretokenization: str = "whitespace", groups=None,
                      cohesion_signal: CohesionSignal | None = None) -> SurveyBPE:
    """Entrenar la regla pedida con el esquema de pretokenización pedido.

    `type_means`: obligatorio para `information` (ver `survey.information`).
    `groups`: un grupo por texto, para `dispersion` (por defecto, uno por texto).
    `cohesion_signal`: obligatorio para `cohesion` (ver `survey.cohesion`).
    La señal debe haberse calculado con el mismo esquema.
    """
    if rule not in RULES:
        raise ValueError(f"Regla desconocida: {rule}; usar una de {RULES}")
    if isinstance(texts, str):
        raise TypeError("Pasar una colección de textos, por ejemplo [texto]")
    if num_merges < 0 or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("Fusiones no negativas y alpha en (0, 1]")
    scheme = check_scheme(pretokenization)
    use_information, use_dispersion, use_cohesion = rule == "information", rule == "dispersion", rule == "cohesion"
    if use_information and type_means is None:
        raise ValueError("La regla de información requiere type_means")
    if use_cohesion and cohesion_signal is None:
        raise ValueError("La regla de cohesión requiere cohesion_signal")
    texts = list(texts)
    if use_dispersion:
        groups = list(range(len(texts))) if groups is None else list(groups)
        if len(groups) != len(texts):
            raise ValueError("Se requiere un grupo por texto")

    corpus: Counter = Counter()
    type_group_counts: defaultdict = defaultdict(Counter)
    group_bytes: Counter = Counter()
    for index, text in enumerate(texts):
        if use_dispersion:
            group_bytes[groups[index]] += len(text.encode("utf-8"))
        for part in pretokenize(text, scheme):
            key = tuple(part)
            corpus[key] += 1
            if use_dispersion:
                type_group_counts[key][groups[index]] += 1
    parts = sorted(corpus)
    words = [list(part) for part in parts]
    weights = [corpus[part] for part in parts]

    information = None
    scale = 1
    if use_information:
        information = []
        for part in parts:
            values = type_means.get(bytes(part))
            if values is None:
                raise ValueError("type_means no cubre un tipo del corpus (¿señal de otro esquema de pretokenización o de otros textos?)")
            if len(values) != len(part) or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("La señal debe contener valores finitos no negativos por byte")
            information.append(values)
        # Los denominadores de los floats son potencias de dos: el máximo es
        # múltiplo de todos, así la conversión a enteros es exacta.
        scale = max((v.as_integer_ratio()[1] for values in information for v in values), default=1)
        information = [[numerator * (scale // denominator) for numerator, denominator in (v.as_integer_ratio() for v in values)]
                       for values in information]

    type_groups = None
    total_bytes = 0
    min_share = 0.0
    if use_dispersion:
        type_groups = [tuple(type_group_counts[part].items()) for part in parts]
        total_bytes, min_share = dispersion_scale(group_bytes)
    type_folds = None
    if use_cohesion:
        type_folds = []
        for part, weight in zip(parts, weights):
            frequencies = cohesion_signal.type_fold_counts.get(bytes(part))
            if (frequencies is None or len(frequencies) != 2 or any(type(f) is not int or f < 0 for f in frequencies)
                    or sum(frequencies) != weight):
                raise ValueError("Las frecuencias de mitades no coinciden con el corpus (¿otro esquema de pretokenización?)")
            type_folds.append(frequencies)

    frequency: dict[Pair, int] = {}
    savings: dict[Pair, int] = {}
    products: dict[Pair, int] = {}
    group_savings: dict[Pair, dict] = {}
    fold_savings = ({}, {})
    containing: defaultdict[Pair, set[int]] = defaultdict(set)

    def account(index: int, sign: int, touched: set[Pair]) -> None:
        """Sumar (sign=1) o restar (sign=-1) la contribución de un tipo a cada par."""
        tokens, weight = words[index], weights[index] * sign
        values = information[index] if use_information else None
        next_free: dict[Pair, int] = {}
        for position in range(len(tokens) - 1):
            pair = (tokens[position], tokens[position + 1])
            touched.add(pair)
            count = frequency.get(pair, 0) + weight
            if count:
                frequency[pair] = count
            else:
                frequency.pop(pair, None)
                savings.pop(pair, None)
                products.pop(pair, None)
                group_savings.pop(pair, None)
                fold_savings[0].pop(pair, None)
                fold_savings[1].pop(pair, None)
                continue
            if position >= next_free.get(pair, 0):
                next_free[pair] = position + 2
                savings[pair] = savings.get(pair, 0) + weight
                if use_information:
                    products[pair] = products.get(pair, 0) + weight * values[position] * values[position + 1]
                if use_dispersion:
                    by_group = group_savings.setdefault(pair, {})
                    for group, occurrences in type_groups[index]:
                        updated = by_group.get(group, 0) + sign * occurrences
                        if updated:
                            by_group[group] = updated
                        else:
                            del by_group[group]
                if use_cohesion:
                    for fold in (0, 1):
                        fold_savings[fold][pair] = fold_savings[fold].get(pair, 0) + sign * type_folds[index][fold]
            if sign > 0:
                containing[pair].add(index)

    for index in range(len(words)):
        account(index, 1, set())
    n = sum(len(tokens) * weight for tokens, weight in zip(words, weights))
    s1 = s2 = 0
    if use_information:
        s1 = sum(weight * sum(values) for values, weight in zip(information, weights))
        s2 = sum(weight * sum(v * v for v in values) for values, weight in zip(information, weights))
        if s1 <= 0:
            raise ValueError("La información total debe ser positiva")
    heap = _MaxHeap(frequency if rule == "bpe" else savings)
    generator = random.Random(seed)
    cohesion_cache: dict = {}
    vocabulary = [bytes([value]) for value in range(256)]
    steps, trace = [], []

    for _ in range(num_merges):
        if not frequency:
            break
        if rule in ("bpe", "bpe_a"):
            pair = heap.top()
        else:
            maximum = savings[heap.top()]
            admissible = heap.at_least(alpha * maximum)
            if rule == "random":
                pair = generator.choice(sorted(admissible))
            elif use_information:
                pair = min(admissible, key=lambda c: ((s2 + 2 * products[c]) * (n - savings[c]), c))
                n_after, s2_after = n - savings[pair], s2 + 2 * products[pair]
                trace.append({
                    "pair": pair, "s1": s1 / scale, "s2_before": s2 / scale ** 2,
                    "s2_after": s2_after / scale ** 2, "n_before": n, "n_after": n_after,
                    "a_max": maximum, "saved": savings[pair], "product": products[pair] / scale ** 2,
                    "admissible": len(admissible),
                    "cv_before": math.sqrt(max(0.0, (n * s2 - s1 * s1) / (s1 * s1))),
                    "cv_after": math.sqrt(max(0.0, (n_after * s2_after - s1 * s1) / (s1 * s1))),
                })
            elif use_dispersion:
                best = best_n = best_v = None
                for candidate in admissible:
                    saved = savings[candidate]
                    numerator = total_bytes * saved
                    for group, v in group_savings[candidate].items():
                        share = group_bytes[group] * saved
                        numerator += abs(v * total_bytes - share) - share
                    # Menor DP = numerator / saved; comparación exacta por producto cruzado.
                    if best is None or numerator * best_v < best_n * saved or (numerator * best_v == best_n * saved and candidate < best):
                        best, best_n, best_v = candidate, numerator, saved
                pair = best
                dp = best_n / (2 * best_v * total_bytes)
                trace.append({"pair": pair, "saved": best_v, "a_max": maximum, "admissible": len(admissible),
                              "dp": dp, "dp_normalized": dp / (1 - min_share),
                              "groups_with_pair": len(group_savings[pair])})
            else:
                scores = {}
                for candidate in admissible:
                    pieces = (vocabulary[candidate[0]], vocabulary[candidate[1]])
                    terms = []
                    for fold in (0, 1):
                        count = fold_savings[fold].get(candidate, 0)
                        if count:
                            key = (fold, *pieces)
                            if key not in cohesion_cache:
                                cohesion_cache[key] = cohesion_gain(cohesion_signal.models[1 - fold], *pieces)
                            terms.append(count * cohesion_cache[key])
                    scores[candidate] = math.fsum(terms) / savings[candidate]
                pair = min(admissible, key=lambda c: (-scores[c], -savings[c], c))
                trace.append({"pair": pair, "saved": savings[pair], "a_max": maximum, "admissible": len(admissible),
                              "gain_bits_per_byte": scores[pair],
                              "fold_savings": [fold_savings[fold].get(pair, 0) for fold in (0, 1)]})
        new_id = len(vocabulary)
        occurrences, saved = frequency[pair], savings[pair]
        if use_information:
            s2 += 2 * products[pair]
        touched: set[Pair] = set()
        for index in containing.pop(pair, ()):
            if pair not in zip(words[index], words[index][1:]):
                continue
            account(index, -1, touched)
            values = information[index] if use_information else None
            words[index], merged_values = _merge_with_information(words[index], values, pair, new_id)
            if use_information:
                information[index] = merged_values
            account(index, 1, touched)
        for candidate in touched:
            heap.push(candidate)
        vocabulary.append(vocabulary[pair[0]] + vocabulary[pair[1]])
        steps.append(MergeStep(pair, new_id, occurrences, saved, n, n - saved))
        n -= saved

    return SurveyBPE(tuple(vocabulary), tuple(steps), pretokenization=scheme, rule=rule,
                     alpha=alpha if rule in ALPHA_RULES else None, seed=seed if rule == "random" else None,
                     trace=tuple(trace))
