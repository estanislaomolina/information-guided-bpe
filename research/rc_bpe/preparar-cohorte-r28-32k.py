"""Congela una cohorte web externa sin ejecutar modelos."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

REVISION = "790f515981d3f77a46ee6ca98ea7cf01bec61b4d"
SNAPSHOT = "CC-MAIN-2024-51"
WORDS = re.compile(r"\w+")


def host_of(value):
    if not value:
        return ""
    host = urlsplit(value if "://" in value else "//" + value).hostname or ""
    return host.casefold().rstrip(".").removeprefix("www.")


def rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def normalized(text):
    return " ".join(WORDS.findall(text.casefold()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".manifest.json").exists():
        parser.error("La cohorte ya existe")
    from datasets import load_dataset

    training = args.data / "train.jsonl"
    development = args.data / "model_dev.jsonl"
    sources = (training, development)
    blocked_hosts = set()
    for path in sources:
        print(f"Indexando hosts de {path.name}", flush=True)
        blocked_hosts.update(host_of(row.get("host")) for row in rows(path))

    source = load_dataset("HuggingFaceFW/fineweb", name=SNAPSHOT, revision=REVISION,
                          split="train", streaming=True)
    candidates = []
    candidate_hosts = set()
    for row in source:
        text = row["text"]
        data = text.encode()
        host = host_of(row["url"])
        if not host or host in blocked_hosts or host in candidate_hosts:
            continue
        if not 512 <= len(data) <= 16384:
            continue
        candidates.append({"id": row["id"], "host": host, "group": host, "texts": {"en": text}})
        candidate_hosts.add(host)
        if len(candidates) == 1024:
            break
    if len(candidates) != 1024:
        raise ValueError("No se encontraron 1.024 candidatos")
    keys = {}
    anchors = {}
    for i, row in enumerate(candidates):
        text = normalized(row["texts"]["en"])
        key = hashlib.sha256(text.encode()).digest()
        keys.setdefault(key, set()).add(i)
        words = text.split()
        for j in {0, (len(words) - 12) // 2, len(words) - 12}:
            if j >= 0 and len(words) - j >= 12:
                phrase = " ".join(words[j:j+12])
                anchors.setdefault(phrase, set()).add(i)
    prefixes = {phrase.split()[0] for phrase in anchors}
    blocked = set()
    for path in sources:
        print(f"Auditando coincidencias textuales en {path.name}", flush=True)
        for row in rows(path):
            text = normalized(row["texts"]["en"])
            blocked.update(keys.get(hashlib.sha256(text.encode()).digest(), ()))
            seen = set()
            words = text.split()
            for index, word in enumerate(words[:-11]):
                if word in prefixes:
                    hits = anchors.get(" ".join(words[index:index+12]))
                    if hits:
                        blocked.update(seen & hits)
                        seen.update(hits)
    selected = []
    seen_text = set()
    for i, row in enumerate(candidates):
        key = normalized(row["texts"]["en"])
        if i in blocked or key in seen_text:
            continue
        seen_text.add(key)
        selected.append(row)
        if len(selected) == 256:
            break
    if len(selected) != 256:
        raise ValueError("No quedaron 256 grupos auditados")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"dataset": "HuggingFaceFW/fineweb", "snapshot": SNAPSHOT, "revision": REVISION,
              "candidates": len(candidates), "rejected_text_overlap": len(blocked),
              "documents": len(selected), "groups": len(selected),
              "bytes": sum(len(row["texts"]["en"].encode()) for row in selected),
              "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
              "audit": "exact normalized text, exact hostname, two sampled 12-word anchors"}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
