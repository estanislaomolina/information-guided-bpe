#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
RUN="${1:?Indicar carpeta de tanda}"
mkdir -p "$RUN"
exec 9>"$RUN/.lock"
flock -n 9 || { printf 'La tanda ya esta en ejecucion\n' >&2; exit 1; }
WORK="/scratch/$USER/work"
PYTHON="$WORK/venvs/igbpe/bin/python"
ARGS=(
  --data "$WORK/information-guided-bpe-main-20261123/data/dolma_scale_main_v1"
  --gpu-excluded-groups receipts/piloto-grupos-excluidos.json
  --quick receipts/r28-development.json
  --stage verification
  --development receipts/r28-xs2048-development/result.json
  --prior receipts/r28-xs2048-verification/result.json
  --previous-cuda "$WORK/replica-cuda-r28-v2/outputs/r28-cuda-20261201T230650Z/result.json"
  --ablation "$WORK/ablacion-cuda-r28/outputs/r28-ablacion-20261201T231425Z/result.json"
)
run_stage() {
  local stage=$1
  shift
  printf '\n=== %s ===\n' "$stage"
  "$PYTHON" -u scripts/run_r28_cuda.py "${ARGS[@]}" --model-size "$stage" --out "$RUN/$stage" "$@"
}
run_stage preflight
run_stage s
if "$PYTHON" - "$RUN/s/result.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    c = json.load(f)["equal_compute"]["recency/bpe"]
lower = 100 * (1 - c["conservative"]["upper"])
print(f"Confirmacion s: mejora {100*(1-c['ratio']):.3f} %, limite inferior {lower:.3f} %")
sys.exit(0 if c["ratio"] <= 0.98 and lower > 0 else 1)
PY
then
  run_stage xl --confirmation "$RUN/s/result.json"
  printf '\nTanda completa: %s\n' "$RUN"
else
  printf '\nLa confirmacion s no habilito XL: %s/s/result.json\n' "$RUN"
fi
