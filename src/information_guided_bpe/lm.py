"""Modelo de lenguaje chico para comparar tokenizadores por bits por byte.

No depende de la regla de fusión: recibe cualquier tokenizador con
`vocabulary` y `encode_part`, como BPE, BPE-A o las variantes futuras. Así el
entrenamiento puede avanzar en paralelo con la regla de información.

Decisiones provisionales de esta referencia, no del experimento principal:
- Cada documento empieza con un BOS que queda fuera del vocabulario del
  tokenizador. El modelo nunca lo predice y no aporta bytes.
- Los documentos se concatenan en un flujo; una ventana puede cortar uno.
- El presupuesto y el calendario de la tasa de aprendizaje se miden en bytes.
  Solo el recorrido secuencial de épocas completas garantiza además recorrer
  el mismo texto entre tokenizadores; muestrear posiciones de token no lo hace.
- El BPB divide la pérdida total, en bits, por los bytes UTF-8 predichos. No
  depende del vocabulario, por eso compara tokenizadores.

Requiere PyTorch y NumPy; el resto del paquete usa solo la biblioteca estándar.
"""

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import math
import time
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bpe import BPE, pretokenize


def default_device() -> str:
    """CUDA en la RTX 4090, MPS en Mac con Apple Silicon y CPU en otro caso."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_documents(tokenizer: BPE, documents: Iterable[str]) -> np.ndarray:
    """Concatenar los documentos codificados, cada uno precedido por BOS.

    Codifica cada bloque distinto de pretokenización una sola vez. Como las
    fusiones nunca cruzan bloques, el resultado coincide con `encode`
    documento por documento.
    """
    bos = len(tokenizer.vocabulary)
    cache: dict[bytes, tuple[int, ...]] = {}
    stream = []
    for document in documents:
        stream.append(bos)
        for part in pretokenize(document):
            if part not in cache:
                cache[part] = tokenizer.encode_part(part)
            stream.extend(cache[part])
    return np.array(stream, dtype=np.int64)


def token_byte_lengths(tokenizer: BPE) -> np.ndarray:
    """Bytes de cada ID; el último corresponde a BOS y vale cero."""
    return np.array([len(piece) for piece in tokenizer.vocabulary] + [0], dtype=np.int64)


def stream_bytes(stream: np.ndarray, byte_lengths: np.ndarray, start: int = 1, block: int = 1 << 22) -> int:
    """Bytes de `stream[start:]` por bloques.

    Igual a `byte_lengths[stream[start:]].sum()` sin materializar un índice
    `int64` del largo del flujo: con un memmap de ~1.700 M tokens ese índice
    ocuparía ~14 GB.
    """
    return sum(int(byte_lengths[stream[i:i + block]].sum()) for i in range(start, len(stream), block))


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context: int = 256
    layers: int = 4
    heads: int = 4
    width: int = 256


class Block(nn.Module):
    """Bloque pre-LayerNorm: atención causal y MLP, cada uno con residuo."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.heads = config.heads
        self.attention_norm = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.projection = nn.Linear(config.width, config.width, bias=False)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, 4 * config.width, bias=False),
            nn.GELU(),
            nn.Linear(4 * config.width, config.width, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(self.attention_norm(x)).split(width, dim=2)
        q, k, v = (t.view(batch, length, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.projection(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    """Transformer decodificador con embeddings de posición aprendidos.

    La proyección de salida comparte pesos con el embedding de tokens, de modo
    que el vocabulario solo agrega parámetros una vez.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def non_embedding_parameters(self) -> int:
        embeddings = {id(self.token_embedding.weight), id(self.position_embedding.weight)}
        return sum(p.numel() for p in self.parameters() if id(p) not in embeddings)

    def train_flops_per_token(self) -> int:
        """Aproximación de Kaplan et al. (2020): 6N más el término de atención.

        Suma la proyección de salida a N: con vocabularios distintos, su costo
        cambia entre tokenizadores y no debe quedar fuera de la comparación.
        """
        c = self.config
        n = self.non_embedding_parameters() + c.vocab_size * c.width
        return 6 * n + 6 * c.layers * c.context * c.width


def piece_initialized_gpt(config: GPTConfig, vocabulary: tuple[bytes, ...], seed: int) -> GPT:
    """Inicialización v1 por identidad de pieza, independiente de su ID.

    Decisión del piloto 08: cada matriz común usa un generador CPU propio,
    identificado por nombre y semilla; cada fila léxica, por sus bytes. BOS
    tiene una etiqueta separada. Se conserva N(0, 0.02), LayerNorm y pesos
    atados de la referencia. No modifica el RNG global ni renumera fusiones.
    Piezas de bytes duplicados no tienen una identidad inequívoca: se rechazan.
    """
    if config.vocab_size != len(vocabulary) + 1 or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Se requiere vocabulario sin duplicados y una posición adicional para BOS")

    def generator(tag):
        digest = hashlib.sha256(str(seed).encode() + b"\0piece-init-v1\0" + tag).digest()
        return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big") % (2**63))

    with torch.random.fork_rng(devices=[]):
        # GPT se construye en CPU: no alterar los generadores CUDA del proceso.
        torch.random.default_generator.manual_seed(seed)
        model = GPT(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name == "token_embedding.weight":
                for index, piece in enumerate(vocabulary):
                    parameter[index].normal_(std=0.02, generator=generator(b"piece\0" + piece))
                parameter[-1].normal_(std=0.02, generator=generator(b"special\0BOS"))
            elif parameter.ndim >= 2:
                parameter.normal_(std=0.02, generator=generator(b"parameter\0" + name.encode()))
    return model


@torch.no_grad()
def evaluate(model: GPT, stream: np.ndarray, byte_lengths: np.ndarray,
             batch_size: int = 32, device: str = "cpu") -> dict:
    """BPB y pérdida por token sobre ventanas consecutivas sin superposición.

    Incluye el resto final mediante padding enmascarado. Cada token posterior
    al BOS inicial se predice una vez. El contexto se reinicia en cada ventana;
    igual contexto en tokens puede cubrir distinta cantidad de bytes.
    """
    context = model.config.context
    bos = len(byte_lengths) - 1
    was_training = model.training
    model.eval()
    losses = []
    predicted_bytes = 0
    for x, targets in stream_batches(stream, context, batch_size, bos):
        y = targets.flatten().to(device)
        x = x.to(device)
        loss = F.cross_entropy(model(x).flatten(0, 1).float(), y, reduction="none")
        losses.append(loss[y != bos].cpu())
        predicted_bytes += int(byte_lengths[targets.numpy()].sum())
    model.train(was_training)
    if not losses or predicted_bytes == 0:
        raise ValueError("La evaluación requiere texto con bytes predichos")
    losses = torch.cat(losses).double()
    return {
        "bpb": losses.sum().item() / math.log(2) / predicted_bytes,
        "loss": losses.mean().item(),
        # Coeficiente de variación de la pérdida por token (hipótesis 2).
        "loss_cv": (losses.std(correction=0) / losses.mean()).item(),
        "tokens": losses.numel(),
        "bytes": predicted_bytes,
    }


def stream_batches(stream: np.ndarray, context: int, batch_size: int, bos: int, first_batch: int = 0):
    """Ventanas consecutivas, sin omisiones ni objetivos repetidos.

    La última ventana se rellena con BOS, que tiene cero bytes y se excluye
    de la pérdida. La atención causal impide que el padding futuro afecte
    objetivos reales. Se exige BOS inicial para contabilizar todo el texto.
    `first_batch` saltea los primeros batches sin leerlos (reanudación).
    """
    if context < 1 or batch_size < 1 or len(stream) < 2 or stream[0] != bos or first_batch < 0:
        raise ValueError("Se requiere contexto/batch positivos y un flujo con BOS y texto")
    for start in range(first_batch * context * batch_size, len(stream) - 1, context * batch_size):
        count = min(context * batch_size, len(stream) - 1 - start)
        rows = (count + context - 1) // context
        x = np.full(rows * context, bos, dtype=np.int64)
        y = x.copy()
        x[:count] = stream[start:start + count]
        y[:count] = stream[start + 1:start + count + 1]
        yield torch.from_numpy(x.reshape(rows, context)), torch.from_numpy(y.reshape(rows, context))


@dataclass(frozen=True)
class TrainConfig:
    byte_budget: int
    batch_size: int = 32
    learning_rate: float = 1e-3
    warmup_fraction: float = 0.02
    weight_decay: float = 0.1
    evaluations: int = 10
    seed: int = 0
    sampling: str = "random"
    comparison_flops: int | None = None


def learning_rate(config: TrainConfig, fraction: float) -> float:
    """Calentamiento lineal y caída coseno hasta 10% según los bytes vistos."""
    if fraction < config.warmup_fraction:
        return config.learning_rate * fraction / config.warmup_fraction
    progress = (fraction - config.warmup_fraction) / (1 - config.warmup_fraction)
    return config.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * min(progress, 1.0))))


class TrainingInterrupted(RuntimeError):
    """La corrida se detuvo a pedido después de guardar su estado completo."""


TRAIN_STATE_FORMAT = "train_state_v2"


def _integer_array_sha256(values: np.ndarray, block: int = 1 << 20) -> str:
    """Huella del contenido entero, independiente del dtype y acotada por bloque.

    Un memmap uint16 y su copia int64 representan el mismo flujo. Se normaliza
    cada bloque a int64 little endian contiguo, sin copiar el flujo completo.
    Incluye el largo para identificar también flujos vacíos o prefijos.
    """
    if values.ndim != 1 or values.dtype.kind not in "iu" or block < 1:
        raise ValueError("Se requiere un vector entero y un bloque positivo")
    digest = hashlib.sha256(b"integer_array_v1\0" + len(values).to_bytes(8, "little"))
    for first in range(0, len(values), block):
        chunk = np.ascontiguousarray(values[first:first + block], dtype="<i8")
        digest.update(memoryview(chunk).cast("B"))
    return digest.hexdigest()


def train(model: GPT, train_stream: np.ndarray, validation_stream: np.ndarray,
          byte_lengths: np.ndarray, config: TrainConfig, device: str = "cpu", *,
          state_path: Path | None = None, checkpoint_seconds: float | None = None,
          should_stop=None, on_compute_comparison=None) -> list[dict]:
    """Entrenar hasta exponer `byte_budget` bytes y registrar exposición y cómputo.

    `random` conserva el muestreo exploratorio del notebook 04.
    `sequential_epochs` exige un presupuesto de épocas completas y recorre
    todos los objetivos en orden: permite igual texto entre tokenizadores.
    Los FLOPs incluyen padding, BOS y todas las posiciones procesadas.

    Reanudación (#13, opcional; sin `state_path` el comportamiento es el de
    siempre). Un modelo ~100M puede superar una sesión de GPU, y rehacerlo desde
    cero desperdicia cómputo. Con `state_path`, el estado completo (pesos,
    AdamW, generador, posición en el flujo, contadores, historial y pérdidas
    pendientes de promediar) se guarda cada `checkpoint_seconds` y cuando
    `should_stop(step)` devuelve verdadero; en ese caso se lanza
    `TrainingInterrupted`. Si el archivo existe al empezar, se continúa desde
    él: el modelo no usa dropout, así que la trayectoria reanudada repite la
    ininterrumpida. Se guarda entre pasos, nunca a mitad de una actualización,
    y se rechaza un estado de otra configuración o de otro flujo. La identidad
    incluye hashes por bloques de train, desarrollo y longitudes de las piezas;
    no basta con que coincidan los tamaños. Los estados v1, sin esa garantía,
    se rechazan: no se migran silenciosamente.

    `on_compute_comparison(model, row)` se llama una vez, justo después de la
    evaluación al alcanzar `comparison_flops`, para guardar ese estado.
    """
    context = model.config.context
    bos = len(byte_lengths) - 1
    if config.byte_budget <= 0 or config.evaluations <= 0 or config.batch_size <= 0:
        raise ValueError("Presupuesto, evaluaciones y batch deben ser positivos")
    if config.sampling not in {"random", "sequential_epochs"}:
        raise ValueError("Muestreo desconocido")
    if config.comparison_flops is not None and config.comparison_flops <= 0:
        raise ValueError("El punto de comparación de FLOPs debe ser positivo")
    if state_path is None and (should_stop is not None or checkpoint_seconds is not None):
        raise ValueError("Interrumpir o guardar periódicamente requiere `state_path`")
    sequential = config.sampling == "sequential_epochs"
    epoch_bytes = stream_bytes(train_stream, byte_lengths)
    if sequential and (epoch_bytes <= 0 or config.byte_budget % epoch_bytes):
        raise ValueError("El recorrido secuencial requiere un presupuesto de épocas completas")
    # El recorrido secuencial lee ventanas con `stream_batches` y admite un
    # memmap compacto (uint16). Solo el muestreo aleatorio necesita el flujo
    # entero como tensor int64.
    data = None if sequential else torch.from_numpy(np.asarray(train_stream, dtype=np.int64))
    lengths = torch.from_numpy(byte_lengths)
    offsets = torch.arange(context + 1)
    generator = torch.Generator().manual_seed(config.seed)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(0.9, 0.95),
    )
    flops_per_position = model.train_flops_per_token()
    history = []
    positions_seen = 0
    batches = iter(stream_batches(train_stream, context, config.batch_size, bos)) if sequential else None
    step = tokens_seen = bytes_seen = 0
    recent_losses = []
    next_evaluation = 0.0
    compute_evaluated = False
    epoch_batch = 0  # batches consumidos de la época actual (recorrido secuencial)
    elapsed_before = 0.0
    identity = {"config": asdict(config), "train_tokens": len(train_stream), "epoch_bytes": epoch_bytes,
                "validation_tokens": len(validation_stream), "model": asdict(model.config)}
    if state_path is not None:
        identity["data_sha256"] = {
            "train": _integer_array_sha256(train_stream),
            "validation": _integer_array_sha256(validation_stream),
            "byte_lengths": _integer_array_sha256(byte_lengths),
        }
    if state_path is not None and Path(state_path).exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("format") != TRAIN_STATE_FORMAT or state["identity"] != identity:
            raise ValueError("El estado guardado corresponde a otra configuración o a otro flujo")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        counters = state["counters"]
        step, tokens_seen, bytes_seen = counters["step"], counters["tokens_seen"], counters["bytes_seen"]
        positions_seen, next_evaluation = counters["positions_seen"], counters["next_evaluation"]
        compute_evaluated, epoch_batch = counters["compute_evaluated"], counters["epoch_batch"]
        elapsed_before = counters["seconds"]
        history = state["history"]
        recent_losses = [] if state["recent_losses"] is None else list(state["recent_losses"].to(device).unbind())
        if sequential:
            batches = iter(stream_batches(train_stream, context, config.batch_size, bos, epoch_batch))
    started = time.perf_counter()
    last_saved = started

    def save_state():
        state = {"format": TRAIN_STATE_FORMAT, "identity": identity,
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "generator": generator.get_state(),
                 "counters": {"step": step, "tokens_seen": tokens_seen, "bytes_seen": bytes_seen,
                              "positions_seen": positions_seen, "next_evaluation": next_evaluation,
                              "compute_evaluated": compute_evaluated, "epoch_batch": epoch_batch,
                              "seconds": elapsed_before + time.perf_counter() - started},
                 "history": history,
                 "recent_losses": torch.stack(recent_losses).cpu() if recent_losses else None}
        partial = Path(str(state_path) + ".part")
        torch.save(state, partial)
        os.replace(partial, state_path)  # atómico: nunca queda un estado a medio escribir

    model.train()
    while True:
        regular_due = bytes_seen >= next_evaluation
        compute_due = (config.comparison_flops is not None and not compute_evaluated
                       and positions_seen * flops_per_position >= config.comparison_flops)
        if regular_due or compute_due:
            row = evaluate(model, validation_stream, byte_lengths, config.batch_size, device)
            train_loss = torch.stack(recent_losses).mean().item() if recent_losses else float("nan")
            history.append({
                "step": step, "train_tokens": tokens_seen, "train_bytes": bytes_seen,
                "train_flops": positions_seen * flops_per_position,
                "seconds": elapsed_before + time.perf_counter() - started, "train_loss": train_loss,
                # Primer paso que alcanza el presupuesto fijo. Registrar el
                # exceso de un batch; no interpolar BPB ni llamarlo igualdad exacta.
                "compute_comparison": compute_due,
                **{f"val_{key}": value for key, value in row.items()},
            })
            recent_losses = []
            if regular_due:
                next_evaluation += config.byte_budget / config.evaluations
            compute_evaluated = compute_evaluated or compute_due
            if compute_due and on_compute_comparison is not None:
                on_compute_comparison(model, history[-1])
            if bytes_seen >= config.byte_budget:
                break
        if state_path is not None:
            if should_stop is not None and should_stop(step):
                save_state()
                raise TrainingInterrupted(f"Estado guardado en el paso {step}: {state_path}")
            if checkpoint_seconds is not None and time.perf_counter() - last_saved >= checkpoint_seconds:
                save_state()
                last_saved = time.perf_counter()
        if sequential:
            try:
                x, y = next(batches)
            except StopIteration:
                batches = iter(stream_batches(train_stream, context, config.batch_size, bos))
                epoch_batch = 0
                x, y = next(batches)
            epoch_batch += 1
        else:
            starts = torch.randint(len(data) - context, (config.batch_size,), generator=generator)
            windows = data[starts[:, None] + offsets]
            x, y = windows[:, :-1], windows[:, 1:]
        if not (y != bos).any():
            continue
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(config, bytes_seen / config.byte_budget)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten().to(device), ignore_index=bos)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        recent_losses.append(loss.detach())
        step += 1
        positions_seen += x.numel()
        tokens_seen += int((y != bos).sum())
        bytes_seen += int(lengths[y].sum())
    return history


@torch.no_grad()
def generate(model: GPT, tokenizer: BPE, prompt: str, max_new_tokens: int = 80,
             temperature: float = 0.8, seed: int = 0, device: str = "cpu") -> str:
    """Muestrear una continuación; se detiene si el modelo predice BOS.

    Decodifica con reemplazo porque el muestreo puede cortar un carácter UTF-8.
    """
    bos = len(tokenizer.vocabulary)
    ids = [bos] + tokenizer.encode(prompt)
    generator = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.config.context:]], device=device)
        probabilities = torch.softmax(model(x)[0, -1].float().cpu() / temperature, dim=-1)
        next_id = int(torch.multinomial(probabilities, 1, generator=generator))
        if next_id == bos:
            break
        ids.append(next_id)
    model.train(was_training)
    return b"".join(tokenizer.vocabulary[i] for i in ids[1:]).decode("utf-8", errors="replace")
