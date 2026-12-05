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
    """Cargar un tokenizador guardado; también lee el formato de Scaffold-BPE (#16)."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if saved.get("format") == "scaffold_tokenizer_v1":
        from .scaffold_bpe import load  # import tardío: scaffold_bpe importa este módulo
        return load(path)
    return SurveyBPE.from_json(saved)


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


STREAM_FORMAT = "token_stream_v1"


def stream_dtype(vocabulary_size: int):
    """Entero sin signo más chico que representa las piezas más BOS.

    Con 32.768 piezas los IDs llegan a 32.768 (BOS) y entran en `uint16`: un
    cuarto de la memoria de `int64`. Orden de bytes explícito (little endian)
    para que el archivo signifique lo mismo en otra máquina.
    """
    import numpy as np

    return np.dtype("<u2") if vocabulary_size + 1 <= 2**16 else np.dtype("<u4")


def encode_to_file(tokenizer: BPE, documents, path: Path, *, scheme: str | None = None,
                   block_tokens: int = 1 << 20, cache_limit: int = 1 << 20) -> dict:
    """Escribir en disco el mismo flujo que `encode_documents`, por bloques.

    Decisión operativa (#13): con ~7 GiB de train, la lista de Python y el
    array `int64` de `encode_documents` necesitarían decenas de GB de RAM. Acá
    solo viven en memoria un bloque de `block_tokens` IDs y un caché acotado de
    bloques de pretokenización; vaciar el caché no cambia la salida porque
    `encode_part` es determinista. El archivo es binario crudo con `dtype` y
    largo declarados en el resultado; se escribe en `.part` y se renombra al
    final, así una interrupción no deja un flujo truncado con nombre válido.

    Controla que los bytes UTF-8 de los documentos coincidan con los bytes que
    reconstruyen las piezas codificadas (ahorro sin pérdida ni superposición).
    """
    import hashlib

    import numpy as np

    scheme = check_scheme(scheme or getattr(tokenizer, "pretokenization", "whitespace"))
    if block_tokens < 1 or cache_limit < 1:
        raise ValueError("Bloque y caché deben ser positivos")
    bos = len(tokenizer.vocabulary)
    dtype = stream_dtype(len(tokenizer.vocabulary))
    lengths = np.array([len(piece) for piece in tokenizer.vocabulary] + [0], dtype=np.int64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    totals = {"tokens": 0, "documents": 0, "text_bytes": 0, "coded_bytes": 0}
    cache: dict[bytes, tuple[int, ...]] = {}
    buffer: list[int] = []
    try:
        with partial.open("wb") as handle:
            def flush():
                block = np.array(buffer, dtype=dtype)
                buffer.clear()
                raw = block.tobytes()
                handle.write(raw)
                digest.update(raw)
                totals["tokens"] += len(block)
                totals["coded_bytes"] += int(lengths[block].sum())

            for document in documents:
                totals["documents"] += 1
                totals["text_bytes"] += len(document.encode("utf-8"))
                buffer.append(bos)
                for part in pretokenize(document, scheme):
                    ids = cache.get(part)
                    if ids is None:
                        if len(cache) >= cache_limit:
                            cache.clear()
                        ids = cache[part] = tokenizer.encode_part(part)
                    buffer.extend(ids)
                if len(buffer) >= block_tokens:
                    flush()
            if buffer:
                flush()
        if totals["documents"] == 0:
            raise ValueError("No hay documentos para codificar")
        if totals["coded_bytes"] != totals["text_bytes"]:
            raise AssertionError("La codificación por bloques no conserva los bytes del texto")
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(path)
    return {"format": STREAM_FORMAT, "dtype": dtype.str, "bos": bos, "tokens": totals["tokens"],
            "documents": totals["documents"], "text_bytes": totals["text_bytes"], "sha256": digest.hexdigest()}


def open_stream(path: Path, meta: dict):
    """Abrir un flujo de `encode_to_file` como memmap de solo lectura (no lo copia a RAM)."""
    import numpy as np

    if meta.get("format") != STREAM_FORMAT:
        raise ValueError("Formato de flujo desconocido")
    dtype = np.dtype(meta["dtype"])
    if Path(path).stat().st_size != meta["tokens"] * dtype.itemsize:
        raise ValueError("El tamaño del flujo no coincide con sus metadatos")
    return np.memmap(path, dtype=dtype, mode="r", shape=(meta["tokens"],))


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
