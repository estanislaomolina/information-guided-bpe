"""Contraste BPE con salida literal o de copia sobre el prefijo expandido."""

import math


def matching_edges(target, copy_actions):
    """Aristas que reconstruyen el texto desde cada prefijo BPE.

    Las listas de candidatos deben derivar del prefijo en cada posición.
    El filtro de coincidencia usa el objetivo solo para puntuar rutas.
    """
    if len(copy_actions) != len(target):
        raise ValueError("Hace falta una lista de candidatos por posición")
    for index, literal in enumerate(target):
        edges = [(index + 1, literal)]
        for action, emitted in copy_actions[index]:
            if not emitted:
                raise ValueError("Una copia debe emitir al menos un token")
            end = index + len(emitted)
            if tuple(target[index:end]) == tuple(emitted):
                edges.append((end, action))
        yield edges


def log_probability(target, copy_actions, log_probs):
    """Log-probabilidad marginal con distribuciones normalizadas por prefijo.

    log_probs incluye la masa de acciones incorrectas. El llamador debe
    enmascarar las copias inválidas antes del log-softmax.
    """
    import torch

    if log_probs.ndim != 2 or log_probs.shape[0] != len(target):
        raise ValueError("Se esperaba una distribución por prefijo")
    arrivals = [[] for _ in range(len(target) + 1)]
    arrivals[0].append(log_probs.new_zeros(()))
    for index, edges in enumerate(matching_edges(target, copy_actions)):
        score = torch.logsumexp(torch.stack(arrivals[index]), dim=0)
        for end, action in edges:
            if not 0 <= action < log_probs.shape[1]:
                raise ValueError("ID de acción fuera de rango")
            arrivals[end].append(score + log_probs[index, action])
    return torch.logsumexp(torch.stack(arrivals[-1]), dim=0)


def self_test():
    import torch

    # Cada prefijo ofrece A, B y una acción de copia. En 0 no hay historial
    # y se enmascara la copia. En 2 se puede copiar el AB ya leído.
    target = (0, 1, 0, 1)
    actions = ((), (), ((2, (0, 1)),), ())
    valid = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    logits = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 1.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64, requires_grad=True,
    )
    log_probs = logits.masked_fill(~valid, -torch.inf).log_softmax(dim=-1)
    probs = log_probs.exp()
    literal = probs[0, 0] * probs[1, 1] * probs[2, 0] * probs[3, 1]
    copied = probs[0, 0] * probs[1, 1] * probs[2, 2]
    marginal = log_probability(target, actions, log_probs)
    torch.testing.assert_close(marginal.exp(), literal + copied)
    torch.testing.assert_close(
        log_probability(target, ((),) * len(target), log_probs).exp(), literal,
    )
    # A la misma longitud se deben sumar solo rutas que decodifican al texto.
    conflicting = ((), (), ((2, (1, 0)),), ())
    torch.testing.assert_close(log_probability(target, conflicting, log_probs).exp(), literal)
    (-marginal).backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~valid] == 0).all()
    print(f"Rutas literal y copia verificadas. P(texto)={math.exp(marginal.item()):.6f}")


if __name__ == "__main__":
    self_test()
