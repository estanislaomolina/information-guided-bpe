"""Tokenizador BPE que recuerda su esquema de pretokenización y su regla.

Extiende `BPE` sin modificarla: mismas fusiones, mismo `encode_part`, mismo
`decode`. Solo `encode` usa el esquema guardado. Los campos nuevos son
keyword-only, así que no alteran la construcción posicional de las clases de
referencia.

El formato JSON usa claves distintas de las de `iteration.save_tokenizer`
(`pieces_hex`, `merges`) a propósito: `iteration.load_tokenizer` fallaría con
un `KeyError` en vez de cargar en silencio un tokenizador `gpt2` como si fuera
`whitespace`, lo que codificaría mal.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from ..bpe import BPE, MergeStep
from .pretokenization import check_scheme, pretokenize

FORMAT = "survey_tokenizer_v1"


@dataclass(frozen=True)
class SurveyBPE(BPE):
    pretokenization: str = field(default="whitespace", kw_only=True)
    rule: str = field(default="bpe", kw_only=True)
    alpha: float | None = field(default=None, kw_only=True)
    seed: int | None = field(default=None, kw_only=True)
    trace: tuple = field(default=(), kw_only=True)

    def encode(self, text: str) -> list[int]:
        encoded = []
        for part in pretokenize(text, self.pretokenization):
            encoded.extend(self.encode_part(part))
        return encoded

    def to_json(self, metadata: dict | None = None) -> dict:
        return {"format": FORMAT, "pretokenization": self.pretokenization, "rule": self.rule,
                "alpha": self.alpha, "seed": self.seed, "metadata": metadata or {},
                "pieces_hex": [piece.hex() for piece in self.vocabulary],
                "merges": [asdict(step) for step in self.steps], "trace": list(self.trace)}

    @classmethod
    def from_json(cls, saved: dict) -> "SurveyBPE":
        if saved.get("format") != FORMAT:
            raise ValueError(f"Formato desconocido: se esperaba {FORMAT}")
        steps = tuple(MergeStep(pair=tuple(step["pair"]), **{k: v for k, v in step.items() if k != "pair"})
                      for step in saved["merges"])
        return cls(tuple(bytes.fromhex(piece) for piece in saved["pieces_hex"]), steps,
                   pretokenization=check_scheme(saved["pretokenization"]), rule=saved["rule"],
                   alpha=saved["alpha"], seed=saved["seed"],
                   trace=tuple({**entry, "pair": tuple(entry["pair"])} if "pair" in entry else entry
                               for entry in saved["trace"]))


def save_tokenizer(path: Path, tokenizer: SurveyBPE, metadata: dict | None = None) -> None:
    Path(path).write_text(json.dumps(tokenizer.to_json(metadata), ensure_ascii=False, indent=2, allow_nan=False),
                          encoding="utf-8")


def load_tokenizer(path: Path) -> SurveyBPE:
    return SurveyBPE.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def encode_documents(tokenizer: BPE, documents, scheme: str | None = None):
    """Equivalente de `lm.encode_documents` que respeta el esquema del tokenizador.

    Misma salida (BOS al inicio de cada documento, un bloque codificado una
    sola vez); con `whitespace` coincide exactamente con la de `lm`. Se
    reimplementa aquí para no importar PyTorch en la etapa de tokenizadores.
    """
    import numpy as np

    scheme = check_scheme(scheme or getattr(tokenizer, "pretokenization", "whitespace"))
    bos = len(tokenizer.vocabulary)
    cache: dict[bytes, tuple[int, ...]] = {}
    stream = []
    for document in documents:
        stream.append(bos)
        for part in pretokenize(document, scheme):
            if part not in cache:
                cache[part] = tokenizer.encode_part(part)
            stream.extend(cache[part])
    return np.array(stream, dtype=np.int64)


def prefix(tokenizer: SurveyBPE, vocabulary_size: int) -> SurveyBPE:
    """Tokenizador de `vocabulary_size` piezas como prefijo de uno más grande.

    Cada regla decide el paso k solo con el estado hasta k (la aleatoria, con su
    generador en orden), así que entrenar 32K y cortar da exactamente lo mismo
    que entrenar 16K por separado. Ahorra una corrida por tamaño; el notebook 15
    lo comprueba.
    """
    merges = vocabulary_size - 256
    if not 0 <= merges <= len(tokenizer.steps):
        raise ValueError("El tamaño pedido excede las fusiones disponibles")
    trace = tokenizer.trace[:merges] if len(tokenizer.trace) == len(tokenizer.steps) else tokenizer.trace
    return SurveyBPE(tokenizer.vocabulary[:vocabulary_size], tokenizer.steps[:merges],
                     pretokenization=tokenizer.pretokenization, rule=tokenizer.rule, alpha=tokenizer.alpha,
                     seed=tokenizer.seed, trace=tuple(trace))
