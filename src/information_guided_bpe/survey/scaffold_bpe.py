"""Scaffold-BPE sobre la secuencia de uniones de una regla base (#16).

Scaffold-BPE (Lian et al., arXiv 2404.17808, Algoritmo 1) no cambia qué pares
se unen en el texto de entrenamiento: después de cada unión (a, b) -> t, resta
los reemplazos de la frecuencia propia de a y b, y marca como *andamio* a la
pieza activa cuya frecuencia quedó por debajo de la cabeza de la cola. Los
andamios no cuentan en el tamaño del vocabulario y vuelven a la cola con su
frecuencia; si alguno llega a la cabeza, se reactiva y ocupa esa iteración.
Por eso basta con una construcción más larga de la regla base, que ya fija
el orden de las uniones, para reproducir el entrenamiento: aquí se sigue la
contabilidad unión por unión y se corta al llegar al tamaño activo pedido.

Decisiones operativas, registradas en #16 antes de medir:

- Frecuencia = reemplazos efectivos de cada unión (`tokens_saved`).
- Cabeza de la cola antes de la unión k: el ahorro con que la regla base
  eligió esa unión (BPE: `tokens_saved`; información: el máximo `a_max` de
  su traza) o la frecuencia del andamio más frecuente, si es mayor. En
  empate gana la unión; entre andamios, el de menor id.
- Los 256 bytes nunca son andamio, para conservar la cobertura.
- Con la regla de información (Scaffold+información), la regla elige la
  unión dentro de su filtro y Scaffold marca y reactiva con la frecuencia.

Codificación (Algoritmo 2): uniones de BPE sobre el vocabulario extendido y,
después, cada andamio se deshace recursivamente en sus componentes activos.
Cambia la codificación respecto de BPE: es una ampliación del survey.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path

from . import tokenizers
from .pretokenization import pretokenize

BASE_PIECES = 256
FORMAT = "scaffold_tokenizer_v1"


def _queue_head(tokenizer, index: int) -> int:
    """Frecuencia con que la regla base eligió la unión `index` (la cabeza de su cola)."""
    step = tokenizer.steps[index]
    if tokenizer.rule == "bpe":
        return step.tokens_saved
    trace = tokenizer.trace[index]
    if tuple(trace["pair"]) != tuple(step.pair):
        raise ValueError("La traza no corresponde a la unión")
    return trace["a_max"]


def replay(base, active_size: int) -> dict:
    """Contabilidad de Scaffold-BPE sobre las uniones de `base` hasta `active_size` piezas activas.

    Devuelve cuántas uniones de la base se usan, el conjunto final de
    andamios, la frecuencia propia de cada pieza al terminar y el registro de
    marcas y reactivaciones. Falla si la base no tiene uniones suficientes.
    """
    if base.rule not in ("bpe", "information"):
        raise ValueError("Scaffold se aplica sobre BPE o sobre la regla de información")
    if active_size <= BASE_PIECES:
        raise ValueError("El vocabulario activo debe superar los 256 bytes")
    steps = base.steps
    frequency: dict[int, int] = {}
    scaffold: set[int] = set()
    queue: list[tuple[int, int]] = []          # (−frecuencia, id) de los andamios
    active, used, events = BASE_PIECES, 0, []

    def top_scaffold():
        # Descartar entradas viejas: reactivadas o con frecuencia ya cambiada.
        while queue and (queue[0][1] not in scaffold or -queue[0][0] != frequency[queue[0][1]]):
            heapq.heappop(queue)
        return queue[0] if queue else None

    index = 0
    while active < active_size:
        if index >= len(steps):
            raise ValueError(f"La base tiene {len(steps)} uniones y no alcanza {active_size} piezas activas")
        head = _queue_head(base, index)
        top = top_scaffold()
        if top is not None and -top[0] > head:
            piece = heapq.heappop(queue)[1]
            scaffold.discard(piece)
            active += 1
            events.append(("reactivación", index, piece, frequency[piece]))
            continue
        step = steps[index]
        a, b = step.pair
        frequency[step.token_id] = step.tokens_saved
        for component in (a, b) if a != b else (a, a):
            if component >= BASE_PIECES:
                frequency[component] -= step.tokens_saved
                if component in scaffold:
                    heapq.heappush(queue, (-frequency[component], component))
        active += 1
        used = index = index + 1
        following = _queue_head(base, index) if index < len(steps) else 0
        top = top_scaffold()
        threshold = max(following, -top[0] if top is not None else 0)
        for component in {a, b}:
            if component >= BASE_PIECES and component not in scaffold and frequency[component] < threshold:
                scaffold.add(component)
                heapq.heappush(queue, (-frequency[component], component))
                active -= 1
                events.append(("andamio", index - 1, component, frequency[component]))
    return {"merges_used": used, "scaffold": frozenset(scaffold), "frequency": frequency, "events": events,
            "active_size": active}


@dataclass(frozen=True)
class ScaffoldTokenizer:
    """Tokenizador con andamios: codifica con el vocabulario extendido y deshace los andamios.

    `vocabulary` son solo las piezas activas, numeradas en el orden del
    vocabulario extendido; es lo que vería el modelo.
    """
    extended: tokenizers.SurveyBPE
    scaffold: frozenset
    rule: str = field(default="scaffold")
    vocabulary: tuple = field(init=False)
    _active_ids: dict = field(init=False, repr=False)
    _children: dict = field(init=False, repr=False)

    def __post_init__(self):
        if any(piece < BASE_PIECES or piece >= len(self.extended.vocabulary) for piece in self.scaffold):
            raise ValueError("Los andamios deben ser piezas aprendidas del vocabulario extendido")
        active = [i for i in range(len(self.extended.vocabulary)) if i not in self.scaffold]
        object.__setattr__(self, "vocabulary", tuple(self.extended.vocabulary[i] for i in active))
        object.__setattr__(self, "_active_ids", {old: new for new, old in enumerate(active)})
        pairs = {step.token_id: step.pair for step in self.extended.steps}
        children = {}

        def expand(piece):
            if piece not in children:
                children[piece] = ((self._active_ids[piece],) if piece not in self.scaffold
                                   else expand(pairs[piece][0]) + expand(pairs[piece][1]))
            return children[piece]

        for piece in self.scaffold:
            expand(piece)
        object.__setattr__(self, "_children", children)

    @property
    def pretokenization(self) -> str:
        return self.extended.pretokenization

    def encode_part(self, part: bytes) -> tuple[int, ...]:
        encoded = []
        for piece in self.extended.encode_part(part):
            encoded.extend(self._children[piece] if piece in self.scaffold else (self._active_ids[piece],))
        return tuple(encoded)

    def encode(self, text: str) -> list[int]:
        encoded = []
        for part in pretokenize(text, self.pretokenization):
            encoded.extend(self.encode_part(part))
        return encoded

    def decode(self, ids) -> str:
        return b"".join(self.vocabulary[i] for i in ids).decode("utf-8")


def build(base, active_size: int) -> tuple[ScaffoldTokenizer, dict]:
    """Scaffold sobre `base` con `active_size` piezas activas, y la contabilidad que lo produjo."""
    record = replay(base, active_size)
    extended = tokenizers.prefix(base, BASE_PIECES + record["merges_used"])
    tokenizer = ScaffoldTokenizer(extended, record["scaffold"], rule=f"scaffold_{base.rule}")
    if len(tokenizer.vocabulary) != active_size:
        raise AssertionError("El vocabulario activo no tiene el tamaño pedido")
    return tokenizer, record


def save(path: Path, tokenizer: ScaffoldTokenizer, metadata: dict | None = None) -> None:
    payload = {"format": FORMAT, "rule": tokenizer.rule, "scaffold": sorted(tokenizer.scaffold),
               "extended": tokenizer.extended.to_json(), "metadata": metadata or {}}
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load(path: Path) -> ScaffoldTokenizer:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != FORMAT:
        raise ValueError(f"Formato desconocido: se esperaba {FORMAT}")
    return ScaffoldTokenizer(tokenizers.SurveyBPE.from_json(payload["extended"]), frozenset(payload["scaffold"]),
                             rule=payload["rule"])
