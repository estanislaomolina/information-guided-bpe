"""Cobertura codiciosa de ocurrencias disjuntas dentro de pretokens."""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from math import sqrt

import numpy as np

from ..bpe_cohesion import cohesion_gain
from .minimum_path import MinimumPath, substring_seed
from .pretokenization import pretokenize


def cover(texts, target, *, anchors=None, scheme="gpt2"):
    """Extender una base de bytes o anclas BPE por ahorro marginal."""
    source = substring_seed(texts, 4096, scheme)
    base = source.vocabulary[:256] if anchors is None else anchors.vocabulary
    candidates = source.vocabulary[256:]
    candidate_ids = {piece: index for index, piece in enumerate(candidates) if piece not in base}
    parts = Counter(part for text in texts for part in pretokenize(text, scheme))
    occurrences = defaultdict(list)
    occupied = []
    for index, (part, weight) in enumerate(parts.items()):
        mask = 0
        if anchors is not None:
            offset = 0
            for token in anchors.encode_part(part):
                width = len(anchors.vocabulary[token])
                if width > 1:
                    mask |= ((1 << width) - 1) << offset
                offset += width
        occupied.append(mask)
        for offset in range(len(part)):
            for width in range(2, min(12, len(part) - offset) + 1):
                candidate = candidate_ids.get(part[offset:offset + width])
                if candidate is not None:
                    interval = ((1 << width) - 1) << offset
                    if not mask & interval:
                        occurrences[candidate].append((index, interval, weight))

    def gain(candidate, *, apply=False):
        total = 0
        last_part = -1
        for part, mask, weight in occurrences[candidate]:
            if part != last_part:
                used = occupied[part]
                last_part = part
            if not used & mask:
                total += weight
                used |= mask
                if apply:
                    occupied[part] = used
        return total

    queue = [(-len(piece) * source.scores[index + 256], index)
             for piece, index in candidate_ids.items()]
    heapify(queue)
    vocabulary = list(base)
    while len(vocabulary) < target and queue:
        _, candidate = heappop(queue)
        piece = candidates[candidate]
        current = -(len(piece) - 1) * gain(candidate)
        if queue and (current, candidate) > queue[0]:
            heappush(queue, (current, candidate))
            continue
        gain(candidate, apply=True)
        vocabulary.append(piece)
    frequencies = dict(zip(source.vocabulary, source.scores))
    return MinimumPath(tuple(vocabulary), (), tuple(frequencies.get(piece, 1) for piece in vocabulary), scheme)


def cover_with_resegmentation(texts, target, *, anchors=None, scheme="gpt2", cohesion_models=(),
                              pool=4096, exact_repeats=False, groups=None,
                              balance_candidates=False, balance_gain=True):
    """Agregar piezas según la ganancia de insertarlas en caminos mínimos."""
    raw_parts = Counter(part for text in texts for part in pretokenize(text, scheme))
    balanced_parts = None
    if groups is not None:
        totals = Counter()
        for text, group in zip(texts, groups, strict=True):
            totals[group] += len(text.encode())
        balanced_parts = Counter()
        for text, group in zip(texts, groups, strict=True):
            mass = 1 / sqrt(totals[group])
            for part in pretokenize(text, scheme):
                balanced_parts[part] += mass
    if balance_candidates and balanced_parts is None:
        raise ValueError("Se necesitan grupos para ponderar la lista inicial")
    source = substring_seed(texts, pool, scheme,
                            ranking_weights=balanced_parts if balance_candidates else None)
    base = source.vocabulary[:256] if anchors is None else anchors.vocabulary
    candidates = tuple(dict.fromkeys((*base[256:], *source.vocabulary[256:])))
    token_ids = {piece: index for index, piece in enumerate(candidates)}
    cohesion_scores = None
    if cohesion_models:
        cohesion_scores = np.array([
            np.mean([cohesion_gain(model, piece[:split], piece[split:])
                     for model in cohesion_models for split in range(1, len(piece))])
            for piece in candidates
        ])
    weighted_gain = balanced_parts is not None and balance_gain
    parts = balanced_parts if weighted_gain else raw_parts
    widths = {len(piece) for piece in candidates}
    edges_by_token = [[] for _ in candidates]
    left, right, starts, ends = [], [], [], []
    for index, part in enumerate(parts):
        start = len(left)
        end = start + len(part)
        starts.append(start)
        ends.append(end)
        for offset in range(len(part)):
            for width in widths:
                if offset + width > len(part):
                    continue
                candidate = token_ids.get(part[offset:offset + width])
                if candidate is not None:
                    edges_by_token[candidate].append((index, start + offset, start + offset + width))
            left.append(offset)
            right.append(len(part) - offset)
        left.append(len(part))
        right.append(0)
    flat_edges = [(index, a, b, t) for t, edges in enumerate(edges_by_token) for index, a, b in edges]
    row, edge_start, edge_end, edge_token = np.asarray(flat_edges, dtype=np.int32).T
    weight = np.fromiter(parts.values(), dtype=np.float64 if weighted_gain else np.int32)[row]
    left = np.asarray(left, dtype=np.int32)
    right = np.asarray(right, dtype=np.int32)
    row_end = np.asarray(ends, dtype=np.int32)[row]
    outgoing = defaultdict(list)
    corrections = np.zeros(len(candidates), dtype=np.float64)
    repeated_by_part = defaultdict(list)
    if exact_repeats:
        for candidate, edges in enumerate(edges_by_token):
            per_part = defaultdict(list)
            for index, a, b in edges:
                per_part[index].append((a, b))
            for index, spans in per_part.items():
                if len(spans) > 1:
                    repeated_by_part[index].append((candidate, dict(spans)))
    part_weights = list(parts.values())
    previous_corrections = {}
    allowed = np.ones(len(candidates), dtype=bool)

    def update_corrections(index):
        start, end = starts[index], ends[index]
        baseline = int(left[end])
        for candidate, extra in repeated_by_part.get(index, ()):
            if not allowed[candidate]:
                continue
            distance = list(range(end - start + 1))
            for a in range(start, end):
                shifted = a - start
                cost = distance[shifted] + 1
                distance[shifted + 1] = min(distance[shifted + 1], cost)
                for b in outgoing.get(a, ()):
                    distance[b - start] = min(distance[b - start], cost)
                if a in extra:
                    b = extra[a] - start
                    distance[b] = min(distance[b], cost)
            estimated = sum(max(0, baseline - int(left[a]) - 1 - int(right[b])) for a, b in extra.items())
            exact = baseline - distance[-1]
            delta = (exact - estimated) * part_weights[index]
            key = index, candidate
            corrections[candidate] += delta - previous_corrections.get(key, 0)
            previous_corrections[key] = delta

    def activate(candidate):
        changed = set()
        for index, a, b in edges_by_token[candidate]:
            outgoing[a].append(b)
            changed.add(index)
        for index in changed:
            start, end = starts[index], ends[index]
            left[start:end + 1] = np.arange(end - start + 1)
            right[start:end + 1] = np.arange(end - start, -1, -1)
            for a in range(start, end):
                left[a + 1] = min(left[a + 1], left[a] + 1)
                for b in outgoing.get(a, ()):
                    left[b] = min(left[b], left[a] + 1)
            for a in range(end - 1, start - 1, -1):
                right[a] = min(right[a], right[a + 1] + 1)
                for b in outgoing.get(a, ()):
                    right[a] = min(right[a], right[b] + 1)
            if exact_repeats:
                update_corrections(index)

    vocabulary = list(base)
    if exact_repeats:
        for index in repeated_by_part:
            update_corrections(index)
    for piece in base[256:]:
        candidate = token_ids[piece]
        allowed[candidate] = False
        activate(candidate)
    while len(vocabulary) < target:
        savings = np.maximum(0, left[row_end] - left[edge_start] - 1 - right[edge_end])
        # El score suma ganancias por ocurrencia. Si una pieza se repite en
        # un pretoken, la suma puede contar rutas incompatibles entre sí.
        scores = np.bincount(edge_token, weights=savings * weight, minlength=len(candidates))
        if exact_repeats:
            scores += corrections
        scores[~allowed] = -1
        candidate = int(np.argmax(scores))
        if cohesion_scores is not None and scores[candidate] > 0:
            eligible = allowed & (scores >= 0.98 * scores[candidate])
            candidate = int(np.argmax(np.where(eligible, cohesion_scores, -np.inf)))
        allowed[candidate] = False
        vocabulary.append(candidates[candidate])
        activate(candidate)
    frequencies = dict(zip(source.vocabulary, source.scores))
    return MinimumPath(tuple(vocabulary), (), tuple(frequencies.get(piece, 1) for piece in vocabulary), scheme)


def replace_rare_pieces(seed, texts, *, drop=64):
    """Liberar piezas poco usadas y volver a llenar el vocabulario por cobertura."""
    parts = Counter(part for text in texts for part in pretokenize(text, seed.pretokenization))
    use = Counter()
    for part, count in parts.items():
        for token in seed.encode_part(part):
            use[token] += count
    learned = range(256, len(seed.vocabulary))
    removed = set(sorted(learned, key=lambda token: (use[token], token))[:drop])
    kept = [token for token in range(len(seed.vocabulary)) if token not in removed]
    anchors = MinimumPath(tuple(seed.vocabulary[token] for token in kept), (),
                          tuple(use[token] for token in kept), seed.pretokenization)
    return cover_with_resegmentation(texts, len(seed.vocabulary), anchors=anchors,
                                     scheme=seed.pretokenization)
