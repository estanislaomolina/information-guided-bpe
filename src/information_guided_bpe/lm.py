"""Modelo de lenguaje chico para comparar tokenizadores por bits por byte.

No depende de la regla de fusión: recibe cualquier tokenizador con
`vocabulary` y `encode_part`, como BPE, BPE-A o las variantes futuras. Así el
entrenamiento puede avanzar en paralelo con la regla de información.

Decisiones provisionales de esta referencia, no del experimento principal:
- Cada documento empieza con un BOS que queda fuera del vocabulario del
  tokenizador. El modelo nunca lo predice y no aporta bytes.
- Los documentos se concatenan en un flujo; una ventana puede cortar uno.
- El presupuesto y el calendario de la tasa de aprendizaje se miden en bytes,
  no en pasos: con igual exposición a bytes, cada tokenizador recorre el mismo
  texto aunque necesite otra cantidad de tokens.
- El BPB divide la pérdida total, en bits, por los bytes UTF-8 predichos. No
  depende del vocabulario, por eso compara tokenizadores.

Requiere PyTorch y NumPy; el resto del paquete usa solo la biblioteca estándar.
"""

from dataclasses import dataclass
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


@torch.no_grad()
def evaluate(model: GPT, stream: np.ndarray, byte_lengths: np.ndarray,
             batch_size: int = 32, device: str = "cpu") -> dict:
    """BPB y pérdida por token sobre ventanas consecutivas sin superposición.

    Cada token se predice una vez; el resto final, menor que una ventana, se
    descarta. El primer token de cada ventana no ve contexto previo, por lo que
    el valor solo es comparable entre corridas con el mismo contexto.
    """
    context = model.config.context
    bos = len(byte_lengths) - 1
    windows = (len(stream) - 1) // context
    inputs = torch.from_numpy(stream[:windows * context]).view(windows, context)
    targets = torch.from_numpy(stream[1:windows * context + 1]).view(windows, context)
    was_training = model.training
    model.eval()
    losses = []
    for start in range(0, windows, batch_size):
        x = inputs[start:start + batch_size].to(device)
        y = targets[start:start + batch_size].flatten().to(device)
        loss = F.cross_entropy(model(x).flatten(0, 1).float(), y, reduction="none")
        losses.append(loss[y != bos].cpu())
    model.train(was_training)
    losses = torch.cat(losses).double()
    predicted_bytes = int(byte_lengths[targets.numpy()].sum())
    return {
        "bpb": losses.sum().item() / math.log(2) / predicted_bytes,
        "loss": losses.mean().item(),
        # Coeficiente de variación de la pérdida por token (hipótesis 2).
        "loss_cv": (losses.std(correction=0) / losses.mean()).item(),
        "tokens": losses.numel(),
        "bytes": predicted_bytes,
    }


@dataclass(frozen=True)
class TrainConfig:
    byte_budget: int
    batch_size: int = 32
    learning_rate: float = 1e-3
    warmup_fraction: float = 0.02
    weight_decay: float = 0.1
    evaluations: int = 10
    seed: int = 0


def learning_rate(config: TrainConfig, fraction: float) -> float:
    """Calentamiento lineal y caída coseno hasta 10% según los bytes vistos."""
    if fraction < config.warmup_fraction:
        return config.learning_rate * fraction / config.warmup_fraction
    progress = (fraction - config.warmup_fraction) / (1 - config.warmup_fraction)
    return config.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * min(progress, 1.0))))


def train(model: GPT, train_stream: np.ndarray, validation_stream: np.ndarray,
          byte_lengths: np.ndarray, config: TrainConfig, device: str = "cpu") -> list[dict]:
    """Entrenar hasta exponer `byte_budget` bytes y registrar exposición y cómputo.

    Las ventanas se muestrean al azar con una semilla propia. Los bytes vistos
    suman las longitudes de los tokens objetivo, sin BOS; los FLOPs cuentan
    todas las posiciones procesadas. Devuelve una fila por evaluación.
    """
    context = model.config.context
    bos = len(byte_lengths) - 1
    data = torch.from_numpy(train_stream)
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
    step = tokens_seen = bytes_seen = 0
    recent_losses = []
    next_evaluation = 0.0
    started = time.perf_counter()
    model.train()
    while True:
        if bytes_seen >= next_evaluation:
            row = evaluate(model, validation_stream, byte_lengths, config.batch_size, device)
            train_loss = torch.stack(recent_losses).mean().item() if recent_losses else float("nan")
            history.append({
                "step": step, "train_tokens": tokens_seen, "train_bytes": bytes_seen,
                "train_flops": step * config.batch_size * context * flops_per_position,
                "seconds": time.perf_counter() - started, "train_loss": train_loss,
                **{f"val_{key}": value for key, value in row.items()},
            })
            recent_losses = []
            next_evaluation += config.byte_budget / config.evaluations
            if bytes_seen >= config.byte_budget:
                break
        starts = torch.randint(len(data) - context, (config.batch_size,), generator=generator)
        windows = data[starts[:, None] + offsets]
        x, y = windows[:, :-1], windows[:, 1:]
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
