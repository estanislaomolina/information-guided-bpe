"""Señal de cohesión para cualquier pretokenización.

`bpe_cohesion.crossfit_cohesion` cuenta las frecuencias por mitad con la
pretokenización `whitespace`. Aquí se reutiliza su estimación (mitades y
modelos de n-gramas) y solo se recuentan los tipos con el esquema elegido, con
la misma asignación de grupos a mitades.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from ..bpe_cohesion import CohesionSignal, crossfit_cohesion as _crossfit
from .pretokenization import check_scheme, pretokenize


def crossfit_cohesion(documents, groups, *, pretokenization: str = "whitespace", **settings) -> CohesionSignal:
    scheme = check_scheme(pretokenization)
    documents, groups = list(documents), list(groups)
    signal = _crossfit(documents, groups, **settings)
    if scheme == "whitespace":
        return signal
    assignment = {group: fold for fold, members in enumerate(signal.metadata["fold_groups"]) for group in members}
    counts = [Counter(), Counter()]
    for text, group in zip(documents, groups):
        counts[assignment[group]].update(pretokenize(text, scheme))
    types = counts[0].keys() | counts[1].keys()
    return replace(signal, type_fold_counts={part: (counts[0][part], counts[1][part]) for part in types},
                   metadata={**signal.metadata, "pretokenization": scheme})
