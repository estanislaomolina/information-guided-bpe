"""Smoke test de BPE con cabeza de copia y pérdida marginal."""

import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import tokenizers
    from information_guided_bpe import lm
    from information_guided_bpe.survey.recent_word_copy import pretokenize
    import torch

    module_path = Path(__file__).with_name("bpe-copia-probabilidad.py")
    spec = importlib.util.spec_from_file_location("copy_probability", module_path)
    probability = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probability)
    probability.self_test()

    torch.manual_seed(28)
    torch.set_num_threads(2)
    tokenizer = tokenizers.load_tokenizer(
        args.package / "receipts/r28-xs2048-verification/bpe.json"
    )
    bos = len(tokenizer.vocabulary)
    slots = 128
    text = " Astronomical observations require calibration." * 4
    target = []
    candidates = []
    history = []
    for part in pretokenize(text, tokenizer.pretokenization):
        ids = tuple(tokenizer.encode_part(part))
        available = tuple((bos + 1 + rank, old) for rank, old in enumerate(history))
        for idx in range(len(ids)):
            candidates.append(available if idx == 0 else ())
        target.extend(ids)
        if len(ids) > 1 and part.removeprefix(b" ").decode().isalpha():
            if ids in history:
                history.remove(ids)
            history.insert(0, ids)
            del history[slots:]
    if tokenizer.decode(target) != text or not any(
        len(edges) > 1 for edges in probability.matching_edges(target, candidates)
    ):
        raise ValueError("La muestra necesita rutas de copia reversibles")

    class CopyGPT(lm.GPT):
        def __init__(self, config):
            super().__init__(config)
            self.copy_head = torch.nn.Linear(config.width, slots, bias=False)

        def forward(self, ids):
            positions = torch.arange(ids.shape[1], device=ids.device)
            hidden = self.token_embedding(ids) + self.position_embedding(positions)
            for block in self.blocks:
                hidden = block(hidden)
            hidden = self.norm(hidden)
            return torch.cat((self.head(hidden), self.copy_head(hidden)), dim=-1)

    device = args.device
    model = CopyGPT(lm.GPTConfig(bos + 1, layers=2, heads=4, width=128, context=128)).to(device)
    inputs = torch.tensor([[bos, *target[:-1]]], device=device)
    mask = torch.zeros((len(target), bos + 1 + slots), dtype=torch.bool, device=device)
    mask[:, :bos + 1] = True
    for index, actions in enumerate(candidates):
        for action, _ in actions:
            mask[index, action] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(8):
        optimizer.zero_grad(set_to_none=True)
        log_probs = model(inputs)[0].masked_fill(~mask, -torch.inf).log_softmax(dim=-1)
        loss = -probability.log_probability(target, candidates, log_probs) / len(target)
        loss.backward()
        grad = model.copy_head.weight.grad.norm().item()
        if not torch.isfinite(loss) or not 0 < grad < float("inf"):
            raise ValueError("La cabeza de copia no recibe gradientes finitos")
        optimizer.step()
        if step in (0, 7):
            print(f"{device} paso {step}: NLL/token={loss.item():.6f}, gradiente copia={grad:.6f}")
    print("Smoke test OK")


if __name__ == "__main__":
    main()
