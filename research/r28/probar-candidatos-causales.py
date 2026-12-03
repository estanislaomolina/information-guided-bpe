"""Valida candidatos de copia construidos solo desde IDs BPE ya observados."""

import argparse
from functools import cache
from pathlib import Path
import sys


def candidates(prefix, tokenizer, pretokenize, slots=128):
    import codecs

    decoder = codecs.getincrementaldecoder("utf-8")()
    raw = b"".join(tokenizer.vocabulary[token] for token in prefix)
    text = decoder.decode(raw, final=False)
    # El último pretoken sigue abierto. Un sufijo puede cambiar sus límites.
    parts = pretokenize(text, tokenizer.pretokenization)
    if not isinstance(parts, list):
        parts = list(parts)
    history = []
    for part in parts[:-1]:
        if not part.removeprefix(b" ").decode().isalpha():
            continue
        literal = tuple(tokenizer.encode_part(part))
        if len(literal) <= 1:
            continue
        if literal in history:
            history.remove(literal)
        history.insert(0, literal)
        del history[slots:]
    return tuple(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve() / "scripts"))
    from run_r28_cuda import tokenizers
    from information_guided_bpe.survey.recent_word_copy import pretokenize

    tokenizer = tokenizers.load_tokenizer(
        args.package / "receipts/r28-xs2048-verification/bpe.json"
    )

    @cache
    def options(prefix):
        return candidates(prefix, tokenizer, pretokenize)

    fixtures = (
        (" Astronomical observations! ", "Astronomical.", "Calculations."),
        (" Microscopic observations! ", "Microscopic.", "Results."),
        (" Astronomical observations! M", "icroscopic.", "easurements."),
        (" Astronomical observations! café", "té.", " noir."),
    )
    checks = copies = 0
    for root, suffix_a, suffix_b in fixtures:
        a = tokenizer.encode(root + suffix_a)
        b = tokenizer.encode(root + suffix_b)
        for length in range(min(len(a), len(b)) + 1):
            pa, pb = tuple(a[:length]), tuple(b[:length])
            if pa != pb:
                break
            options_a = candidates(pa, tokenizer, pretokenize)
            options_b = candidates(pb, tokenizer, pretokenize)
            assert options_a == options_b
            assert options_a == options(pa)
            checks += 1
            copies += bool(options_a)
    assert checks > 0 and copies > 0
    assert options(()) == ()
    open_word = tuple(tokenizer.encode(" Astronomical"))
    closed_word = tuple(tokenizer.encode(" Astronomical!"))
    assert options(open_word) == ()
    assert options(closed_word) == (open_word,)
    print(f"{checks} prefijos comunes. {copies} con candidatos de copia.")
    print("Causalidad del selector de referencia OK")


if __name__ == "__main__":
    main()
