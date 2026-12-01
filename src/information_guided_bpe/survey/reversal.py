"""Reversión de cadenas: tarea sintética, ajuste breve idéntico y control de azar (#34).

El survey pide que información no pierda más de 3 puntos porcentuales de exactitud en
reversión de cadenas frente a BPE, **tras un ajuste breve idéntico** para ambos modelos, y
que en el piloto BPE supere claramente el azar. Este módulo define la tarea y el
procedimiento; la decisión estadística está en `noinferioridad`.

**Tarea.** Dada la cadena `s`, el modelo completa `s=` con `reverso(s)` y un salto de línea. Las
cadenas son aleatorias sobre un alfabeto (por defecto minúsculas); su dificultad depende de
cómo el tokenizador las parte, que es justamente lo que se compara. Es una tarea
**sintética**: mide manipulación de cadenas, no lenguaje natural.

**Determinismo y registro.** `make_task` es una función pura de la semilla y los parámetros
(`numpy.random.default_rng`); `task_sha256` identifica la tarea. Las cadenas de prueba
nunca están en el ajuste.

**Ajuste breve idéntico.** Para ambos tokenizadores se fijan y registran (`receipt`): las
mismas cadenas de ajuste, el mismo orden de lotes (hash de los índices), el mismo número de
pasos, tamaño de lote en ejemplos, tasa de aprendizaje y calendario, decaimiento de pesos y
semilla. Lo que cambia es la segmentación (y por tanto el largo en tokens). La pérdida se
calcula solo sobre los tokens de la respuesta. **No es igual cómputo**: con más tokens por
ejemplo, un tokenizador procesa más posiciones en el mismo número de pasos; se registra
la cantidad de tokens de respuesta de cada uno.

**Control de azar.** (a) Azar analítico: probabilidad de acertar la cadena entera adivinando
al azar, `|A|^-L` promediada sobre los largos de prueba. (b) Control entrenado: el mismo
ajuste con las respuestas permutadas entre ejemplos del mismo largo (`shuffled_pairs`), que
mide lo que un modelo logra sin aprender la tarea. «Claramente por encima del azar» exige
declarar un margen (`noinferioridad.beats_chance`).

**Evaluación.** Decodificación voraz; acierto exacto cuando los bytes generados hasta el
primer salto de línea coinciden con el reverso. También se informa la exactitud por
carácter.

Requiere PyTorch para `finetune` y `generate_answers`; el resto usa NumPy.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

import numpy as np

DEFAULT_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
SEPARATOR, TERMINATOR = "=", "\n"


def make_task(seed: int, n_train: int, n_test: int, *, alphabet: str = DEFAULT_ALPHABET,
              min_len: int = 4, max_len: int = 12) -> dict:
    """Cadenas de ajuste y de prueba, deterministas y disjuntas.

    Largo uniforme en `[min_len, max_len]`, letras uniformes del alfabeto. Falla si el
    espacio de cadenas posibles no alcanza para `n_train + n_test` cadenas distintas.
    """
    if (len(set(alphabet)) != len(alphabet) or len(alphabet) < 2 or SEPARATOR in alphabet or TERMINATOR in alphabet
            or not 1 <= min_len <= max_len or min(n_train, n_test) < 1):
        raise ValueError("Alfabeto sin repetidos ni separadores (>= 2 símbolos), largos válidos y tamaños positivos")
    space = sum(len(alphabet) ** length for length in range(min_len, max_len + 1))
    if n_train + n_test > space // 2:
        raise ValueError(f"El espacio de {space} cadenas no alcanza para {n_train + n_test} distintas con holgura")
    rng = np.random.default_rng(seed)
    letters = np.array(list(alphabet))
    chosen: dict[str, None] = {}
    while len(chosen) < n_train + n_test:
        lengths = rng.integers(min_len, max_len + 1, 256)
        for length in lengths:
            chosen[("".join(letters[rng.integers(0, len(letters), int(length))]))] = None
            if len(chosen) == n_train + n_test:
                break
    strings = list(chosen)
    spec = {"seed": seed, "n_train": n_train, "n_test": n_test, "alphabet": alphabet, "min_len": min_len, "max_len": max_len}
    return {"spec": spec, "train": strings[:n_train], "test": strings[n_train:]}


def make_grouped_task(seed: int, n_train: int, n_dev: int, n_test: int, *,
                      alphabet: str = "abcd", min_len: int = 3, max_len: int = 6) -> dict:
    """Partir familias s/reverso(s) antes de separar ajuste/dev/test.

    Conserva `make_task` para reproducir resultados históricos. Esta variante
    evita que una cadena y su reverso caigan en particiones distintas. Muestrea
    largos/caracteres uniformes y rechaza familias repetidas; la distribución
    final queda condicionada a esa unicidad, que se registra en el contrato.
    """
    if (len(set(alphabet)) != len(alphabet) or len(alphabet) < 2
            or SEPARATOR in alphabet or TERMINATOR in alphabet
            or not 1 <= min_len <= max_len or min(n_train, n_dev, n_test) < 1):
        raise ValueError("Alfabeto, largos y tamaños de partición válidos")
    k = len(alphabet)
    space = sum(k ** n for n in range(min_len, max_len + 1))
    palindromes = sum(k ** ((n + 1) // 2) for n in range(min_len, max_len + 1))
    capacity = (space + palindromes) // 2
    total = n_train + n_dev + n_test
    if total > capacity * 0.8:
        raise ValueError("Demasiadas familias para el dominio; conservar margen de muestreo")
    rng = np.random.default_rng(seed)
    chosen, families = [], set()
    while len(chosen) < total:
        length = int(rng.integers(min_len, max_len + 1))
        text = "".join(rng.choice(list(alphabet), size=length))
        key = min(text, text[::-1])
        if key in families:
            continue
        families.add(key);chosen.append(text)
    return {"spec": {"seed": seed, "n_train": n_train, "n_dev": n_dev, "n_test": n_test,
                     "alphabet": alphabet, "min_len": min_len, "max_len": max_len,
                     "unit": "Unicode codepoint", "family": "min(s, reverse(s))",
                     "sampling": "uniform length/characters conditioned on unique reversal family"},
            "train": chosen[:n_train], "dev": chosen[n_train:n_train + n_dev],
            "test": chosen[n_train + n_dev:]}


def task_sha256(task: dict) -> str:
    return hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def training_pairs(strings: Sequence[str]) -> list[tuple[str, str]]:
    """(prompt, respuesta) correctos: `s=` → `reverso(s)\\n`."""
    return [(s + SEPARATOR, s[::-1] + TERMINATOR) for s in strings]


def shuffled_pairs(strings: Sequence[str], seed: int) -> list[tuple[str, str]]:
    """Control sin señal: respuestas permutadas entre ejemplos del mismo largo.

    La distribución de respuestas es la de la tarea y el largo coincide, pero cada
    respuesta pertenece a otra cadena. Un grupo de un solo ejemplo conserva su respuesta.
    """
    rng = np.random.default_rng(seed)
    answers = {i: s[::-1] + TERMINATOR for i, s in enumerate(strings)}
    by_length: dict[int, list[int]] = {}
    for i, s in enumerate(strings):
        by_length.setdefault(len(s), []).append(i)
    shuffled = dict(answers)
    for group in by_length.values():
        if len(group) > 1:
            shift = int(rng.integers(1, len(group)))
            order = rng.permutation(len(group))
            ordered = [group[j] for j in order]
            for k, i in enumerate(ordered):  # rotación de un permutado: nadie recibe su propia respuesta
                shuffled[i] = answers[ordered[(k + shift) % len(ordered)]]
    return [(s + SEPARATOR, shuffled[i]) for i, s in enumerate(strings)]


def analytic_chance(task: dict) -> dict:
    """Azar analítico: acierto exacto y por carácter adivinando uniformemente."""
    alphabet = len(task["spec"]["alphabet"])
    exact = float(np.mean([alphabet ** -len(s) for s in task["test"]]))
    return {"exact_match": exact, "per_character": 1.0 / alphabet}


def _encode_pair(tokenizer, prompt: str, answer: str) -> tuple[list[int], int]:
    bos = len(tokenizer.vocabulary)
    head = [bos] + list(tokenizer.encode(prompt))
    return head + list(tokenizer.encode(answer)), len(head)


def finetune(model, tokenizer, pairs: Sequence[tuple[str, str]], *, steps: int, batch_size: int, learning_rate: float,
             seed: int, weight_decay: float = 0.0, warmup_fraction: float = 0.1, device: str = "cpu") -> dict:
    """Ajuste breve in situ del modelo sobre `pairs`, con pérdida solo en la respuesta.

    Orden de lotes determinista: permutaciones sucesivas de los ejemplos con una
    semilla (independiente de la segmentación), de modo que dos tokenizadores ven
    **los mismos ejemplos en el mismo orden**. Calendario: calentamiento lineal y caída
    coseno hasta 10 %. Devuelve el recibo del ajuste y la pérdida por paso.
    """
    import torch
    from torch.nn import functional as F

    if steps < 1 or batch_size < 1 or learning_rate <= 0 or not pairs:
        raise ValueError("Pasos, lote, tasa de aprendizaje y ejemplos deben ser positivos")
    encoded = [_encode_pair(tokenizer, p, a) for p, a in pairs]
    context = model.config.context
    if any(len(ids) - 1 > context for ids, _ in encoded):
        raise ValueError(f"Hay ejemplos más largos que el contexto de {context} tokens")
    bos = len(tokenizer.vocabulary)
    rng = np.random.default_rng(seed)
    order, position = np.array([], dtype=np.int64), 0
    batches = []
    for _ in range(steps):
        while len(order) - position < batch_size:
            order = np.concatenate([order[position:], rng.permutation(len(pairs))])
            position = 0
        batches.append(order[position:position + batch_size])
        position += batch_size
    batch_hash = hashlib.sha256(np.concatenate(batches).astype("<i8").tobytes()).hexdigest()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    model.train()
    losses = []
    for step, batch in enumerate(batches):
        fraction = step / steps
        if fraction < warmup_fraction:
            rate = learning_rate * (step + 1) / (warmup_fraction * steps)
        else:
            progress = (fraction - warmup_fraction) / (1 - warmup_fraction)
            rate = learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = rate
        width = max(len(encoded[i][0]) for i in batch)
        x = torch.full((len(batch), width), bos, dtype=torch.long)
        target = torch.full((len(batch), width - 1), -100, dtype=torch.long)
        for row, i in enumerate(batch):
            ids, start = encoded[i]
            x[row, :len(ids)] = torch.tensor(ids)
            target[row, start - 1:len(ids) - 1] = torch.tensor(ids[start:])
        logits = model(x[:, :-1].to(device)).float()
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten().to(device), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    answer_tokens = int(np.mean([len(ids) - start for ids, start in encoded]) * 1000) / 1000
    receipt = {"steps": steps, "batch_size": batch_size, "learning_rate": learning_rate, "weight_decay": weight_decay,
               "warmup_fraction": warmup_fraction, "seed": seed, "examples": len(pairs), "batch_order_sha256": batch_hash,
               "pairs_sha256": hashlib.sha256(json.dumps(list(pairs), ensure_ascii=False).encode()).hexdigest(),
               "mean_answer_tokens": answer_tokens, "mean_example_tokens": float(np.mean([len(ids) for ids, _ in encoded]))}
    return {"receipt": receipt, "losses": losses}


def generate_answers(model, tokenizer, strings: Sequence[str], *, device: str = "cpu", batch_size: int = 64) -> list[str]:
    """Decodificación voraz de la respuesta a cada `s=`, hasta el primer salto de línea.

    Lotes con relleno a la derecha: la atención causal hace que el relleno no cambie la
    predicción de la última posición real. Se generan a lo sumo `len(s) + 1` tokens
    (cada token tiene al menos un byte). Devuelve los bytes antes del salto, decodificados
    con reemplazo.
    """
    import torch

    bos = len(tokenizer.vocabulary)
    context = model.config.context
    pieces = tokenizer.vocabulary
    was_training = model.training
    model.eval()
    answers: list[str] = [""] * len(strings)
    with torch.no_grad():
        for start in range(0, len(strings), batch_size):
            chunk = list(range(start, min(start + batch_size, len(strings))))
            ids = [[bos] + list(tokenizer.encode(strings[i] + SEPARATOR)) for i in chunk]
            generated = [b"" for _ in chunk]
            alive = [True] * len(chunk)
            limit = max(len(strings[i]) for i in chunk) + 1
            for _ in range(limit):
                if not any(alive):
                    break
                width = max(len(s) for s in ids)
                if width > context:
                    raise ValueError("El prompt más la respuesta excede el contexto del modelo")
                x = torch.full((len(chunk), width), bos, dtype=torch.long)
                for row, s in enumerate(ids):
                    x[row, :len(s)] = torch.tensor(s)
                logits = model(x.to(device)).float().cpu()
                for row in range(len(chunk)):
                    if not alive[row]:
                        continue
                    token = int(logits[row, len(ids[row]) - 1].argmax())
                    if token == bos:
                        alive[row] = False
                        continue
                    ids[row].append(token)
                    generated[row] += pieces[token]
                    if TERMINATOR.encode() in generated[row]:
                        alive[row] = False
            for row, i in enumerate(chunk):
                answers[i] = generated[row].split(TERMINATOR.encode())[0].decode("utf-8", errors="replace")
    model.train(was_training)
    return answers


def score_answers(strings: Sequence[str], answers: Sequence[str]) -> dict:
    """Acierto exacto (vector 0/1) y exactitud por carácter contra el reverso."""
    expected = [s[::-1] for s in strings]
    exact = np.array([1.0 if a == e else 0.0 for a, e in zip(answers, expected)])
    chars = [sum(x == y for x, y in zip(a, e)) / len(e) for a, e in zip(answers, expected)]
    return {"correct": exact, "exact_match": float(exact.mean()), "per_character": float(np.mean(chars))}
