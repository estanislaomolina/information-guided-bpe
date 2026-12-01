"""Inventariar un host antes de calibrar o entrenar; no lanza modelos.

Ejemplo, repetido en cada máquina con su Python y almacenamiento:
python scripts/inspect_scale_resources.py --storage-root /scratch/emolinaabeniacar
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from information_guided_bpe.survey.resources import inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, action="append", help="Ruta existente; repetir para varios discos")
    parser.add_argument("--out", type=Path, help="Archivo nuevo; por defecto outputs/resource_inventory/<host>_<fecha>.json")
    args = parser.parse_args()
    report = inventory(args.storage_root or [ROOT])
    report["provenance"] = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__).resolve(), ROOT / "src/information_guided_bpe/survey/resources.py")},
    }
    name = report["hostname"].replace("/", "_") + "_" + report["observed_at_utc"].replace(":", "-") + ".json"
    output = args.out or ROOT / "outputs/resource_inventory" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"report": str(output), "hostname": report["hostname"], "memory": report["memory"],
                      "nvidia_status": report["nvidia"]["status"], "torch": report["torch"],
                      "approved_gpu_slots": None, "max_gpu_hours": None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
