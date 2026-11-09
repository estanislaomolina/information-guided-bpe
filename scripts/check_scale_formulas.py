"""Contrastar las fórmulas de `survey.scale` con instancias reales de `lm.GPT` (requiere PyTorch).

Compara, para cada modelo de la escalera, parámetros no embebidos, totales y FLOPs por token.
Termina con error si alguna fórmula no coincide.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from information_guided_bpe.lm import GPT, GPTConfig
from information_guided_bpe.survey import scale


def main():
    failures = 0
    for name, model in scale.MODEL_LADDER.items():
        for vocabulary in (512, 8192):
            network = GPT(GPTConfig(vocab_size=vocabulary + 1, **model))
            counts = scale.parameter_counts(model, vocabulary)
            real = {"non_embedding": network.non_embedding_parameters(), "total": sum(p.numel() for p in network.parameters()),
                    "flops": network.train_flops_per_token()}
            mine = {"non_embedding": counts["non_embedding"], "total": counts["total"], "flops": scale.flops_per_token(model, vocabulary)}
            ok = real == mine
            failures += not ok
            print(f"{name:3s} vocabulario {vocabulary:5d}: {'coincide' if ok else 'DIFIERE'}  real {real}  fórmula {mine}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
